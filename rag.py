import time
import logging
import psycopg2
from google.api_core.exceptions import ResourceExhausted

from db import get_connection, release_connection
from embeddings import generate_embeddings
from vertexai.generative_models import GenerativeModel
# from google import genai
import vertexai
from config import PROJECT_ID, REGION

# ---------------- RAGAS IMPORTS ----------------
from ragas import evaluate
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)
from datasets import Dataset
from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings
from ragas.embeddings.base import embedding_factory

from ragas.llms import llm_factory
import litellm
from openai import OpenAI

openai_client = OpenAI(api_key="sk-proj")

# -------------------------------------------------------
# Logging Configuration
# -------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# -------------------------------------------------------
# Initialize Vertex AI
# -------------------------------------------------------
vertexai.init(project=PROJECT_ID, location=REGION)

# Gemini Model
gemini = GenerativeModel("gemini-2.5-pro")

# RAGAS Evaluator LLM
# ragas_llm = VertexAI(model_name="gemini-2.5-flash")
ragas_vllm = ChatVertexAI(
    model_name="gemini-1.5-pro",
    temperature=0
)
ragas_ollm = llm_factory(
    "gemini-2.0-flash",
    client=openai_client
)
# RAGAS Embedding model
ragas_embeddings = VertexAIEmbeddings(model_name="textembedding-gecko@003")

vertex_llm = llm_factory(
    "vertex_ai/gemini-1.5-pro-002",
    provider="litellm",
    client=litellm.completion,
    interface="modern"
)
vertex_embeddings = embedding_factory(
    "litellm",
    model="vertex_ai/text-embedding-005",
    interface="modern"
)

# -------------------------------------------------------
# Configurations
# -------------------------------------------------------
SIMILARITY_THRESHOLD = 0.75
MAX_CONTEXT_CHARS = 12000
MAX_RETRIES = 5
context_chunks = []  # Global variable to store retrieved context chunks for evaluation

# -------------------------------------------------------
# Retrieve Similar Chunks from PGVector
# -------------------------------------------------------
def retrieve_chunks(query: str, top_k: int = 3):
    """
    Retrieves top_k similar document chunks from PGVector.
    Applies similarity threshold filtering.
    Returns only text chunks (context).
    """

    conn = None
    cur = None

    try:
        conn = get_connection()
        cur = conn.cursor()

        logging.info("Generating embedding for query...")
        query_embedding = generate_embeddings([query])[0]

        logging.info("Executing similarity search in PGVector...")

        cur.execute("""
            SELECT content,
                   embedding <=> %s::vector AS distance
            FROM v_documents
            WHERE embedding <=> %s::vector < %s
            ORDER BY distance
            LIMIT %s;
        """, (query_embedding, query_embedding, SIMILARITY_THRESHOLD, top_k))

        results = cur.fetchall()

        logging.info(f"Retrieved {len(results)} chunks from database")

        return [r[0] for r in results]

    except Exception as e:
        logging.error(f"Error during retrieval: {str(e)}")
        return []

    finally:
        if cur:
            cur.close()
        if conn:
            release_connection(conn)


# -------------------------------------------------------
# Generate Answer using Gemini (RAG PIPELINE)
# -------------------------------------------------------
def generate_answer(query: str):
    """
    Full RAG Pipeline:
    1. Retrieve chunks
    2. Build prompt safely
    3. Call Gemini with retry mechanism
    """

    logging.info("Starting RAG pipeline...")

    # Step 1: Retrieve relevant chunks
    context_chunks = retrieve_chunks(query)

    if not context_chunks:
        logging.warning("No relevant documents found.")
        return "Information not available in documents", []

    # Step 2: Build context safely
    context_text = "\n\n".join(context_chunks)

    if len(context_text) > MAX_CONTEXT_CHARS:
        logging.warning("Context too large. Truncating...")
        context_text = context_text[:MAX_CONTEXT_CHARS]

    prompt = f"""
    You are an enterprise AI document assistant.

    Rules:
    - Answer strictly from context
    - If not found say: "Information not available in documents"
    - Be concise and factual

    Context:
    {context_text}

    Question:
    {query}

    Answer:
    """

    # Step 3: Retry mechanism
    for attempt in range(MAX_RETRIES):
        try:
            logging.info(f"Calling Gemini (Attempt {attempt+1})...")

            response = gemini.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.2,
                    "max_output_tokens": 512
                }
            )

            logging.info("Gemini response received successfully.")
            logging.info("Context used:")
            for chunk in context_chunks:
                logging.info(chunk)
            return response.text, context_chunks

        except ResourceExhausted:
            wait_time = 2 ** attempt
            logging.warning(f"Rate limit hit (429). Retrying in {wait_time}s...")
            time.sleep(wait_time)

        except Exception as e:
            logging.error(f"LLM error: {str(e)}")
            return "System error occurred while generating response.", []

    return "System busy. Please try again later.", []


# -------------------------------------------------------
# RAGAS EVALUATION FUNCTION
# -------------------------------------------------------
def evaluate_rag(query: str, generated_answer: str, retrieved_contexts: list, ground_truth: str):

    logging.info("Starting RAGAS evaluation...")

    data = {
        "question": [query],
        "answer": [generated_answer],
        "contexts": [retrieved_contexts],
        "ground_truth": [ground_truth]
    }

    dataset = Dataset.from_dict(data)

    logging.info("Dataset created: " + str(dataset))

    metrics = [
        Faithfulness(llm=vertex_llm),
        AnswerRelevancy(llm=vertex_llm, embeddings=vertex_embeddings)
    ]

    result = evaluate(
        dataset,
        metrics=metrics
    )

    logging.info("RAGAS evaluation completed")

    print("\n===== RAGAS METRICS =====")
    print("Faithfulness:", result["faithfulness"])
    print("Answer Relevancy:", result["answer_relevancy"])

    return result

def evaluate_rag_old(query: str, generated_answer: str, retrieved_contexts: list, ground_truth: str):
    """
    Evaluates RAG pipeline using RAGAS metrics.

    Requires:
    - query
    - ground_truth answer (human verified)
    """

    logging.info("Starting RAGAS evaluation...")

    # Run your RAG pipeline
    generated_answer, retrieved_contexts = generate_answer(query)

    # Build RAGAS dataset
    data = {
        "question": [query],
        "answer": [generated_answer],
        "contexts": [retrieved_contexts],
        "ground_truth": [ground_truth]
    }

    dataset = Dataset.from_dict(data)
    logging.info("Dataset created." + str(dataset))
    # Run evaluation
    result = evaluate(
        dataset,
        metrics=[
            Faithfulness(llm=vertex_llm),
            AnswerRelevancy(llm=vertex_llm, embeddings=vertex_embeddings)
            # ContextPrecision(llm=ragas_ollm),
            # ContextRecall(llm=ragas_ollm)
        ]   
    )
    print("Faithfulness:", result["faithfulness"])
    logging.info("RAGAS evaluation completed.")

    return result


# -------------------------------------------------------
# Example Usage
# -------------------------------------------------------
if __name__ == "__main__":

    user_query = "What is the ongoing mission for you as the product manager?"
    
    # IMPORTANT: Human verified answer (needed for recall metric)
    ground_truth_answer = "Backlog refinement is meant to be an ongoing mission for you as the product manager."

    # Run RAG
    answer, _ = generate_answer(user_query)

    print("\nGenerated Answer:")
    print(answer)

    # Run Evaluation
    eval_result = evaluate_rag(user_query, answer, context_chunks,ground_truth_answer)

    print("\nRAGAS Evaluation Results:")
    print(eval_result)