# -------------------------------------------------------
# RAGAS + Vertex AI Setup
# -------------------------------------------------------

import os
import time
import warnings
import logging
import importlib
from datasets import Dataset
from ragas import evaluate

from config import PROJECT_ID, REGION
from db import get_connection, release_connection
from embeddings import generate_query_embedding

# -------------------------------------------------------
# Logging Configuration
# -------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# Reduce noisy warnings from dependencies
warnings.filterwarnings(
    "ignore",
    message="This feature is deprecated as of June 24, 2025*",
    module="vertexai"
)

# -------------------------------------------------------
# LLM Provider Configuration
# -------------------------------------------------------
ACTIVE_LLM = os.getenv("activeLLM", "Vertex").strip().lower()

if ACTIVE_LLM in ("vertex", "vertexai"):
    ACTIVE_LLM = "vertex"
elif ACTIVE_LLM in ("openai",):
    ACTIVE_LLM = "openai"
else:
    raise ValueError(
        "Invalid activeLLM. Use 'OpenAI' or 'Vertex'. "
        f"Got: {os.getenv('activeLLM')}"
    )

def _build_llm_and_embeddings():
    if ACTIVE_LLM == "vertex":
        import vertexai
        from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings

        # Allow overriding via Vertex-specific envs (fallback to existing vars)
        chat_model_id = os.getenv("VERTEX_CHAT_MODEL_ID", os.getenv("RAGAS_CHAT_MODEL_ID", "gemini-1.5-pro"))
        embedding_model_id = os.getenv("VERTEX_EMBED_MODEL_ID", os.getenv("RAGAS_EMBED_MODEL_ID", "text-embedding-005"))

        # Required for Vertex
        os.environ["GOOGLE_CLOUD_PROJECT"] = PROJECT_ID
        os.environ["GOOGLE_CLOUD_REGION"] = REGION
        vertexai.init(project=PROJECT_ID, location=REGION)

        chat_llm = ChatVertexAI(
            model=chat_model_id,
            temperature=0.2,
            max_output_tokens=512
        )
        embeddings = VertexAIEmbeddings(model_name=embedding_model_id)
        return chat_llm, embeddings

    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    chat_model_id = os.getenv("OPENAI_CHAT_MODEL_ID", "gpt-4o-mini")
    embedding_model_id = os.getenv("OPENAI_EMBED_MODEL_ID", "text-embedding-3-small")

    chat_llm = ChatOpenAI(
        model=chat_model_id,
        temperature=0.2,
        max_tokens=512
    )
    embeddings = OpenAIEmbeddings(model=embedding_model_id)
    return chat_llm, embeddings

chat_llm, embeddings_model = _build_llm_and_embeddings()

# -------------------------------------------------------
# Load RAGAS Metric Instances (avoid deprecated imports)
# -------------------------------------------------------
_faithfulness = importlib.import_module("ragas.metrics._faithfulness").faithfulness
_answer_relevancy = importlib.import_module("ragas.metrics._answer_relevance").answer_relevancy
_context_precision = importlib.import_module("ragas.metrics._context_precision").context_precision
_context_recall = importlib.import_module("ragas.metrics._context_recall").context_recall

# -------------------------------------------------------
# Configurations
# -------------------------------------------------------
SIMILARITY_THRESHOLD = 0.75
MAX_CONTEXT_CHARS = 12000
MAX_RETRIES = 5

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
        query_embedding = generate_query_embedding(query, embeddings_model)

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

        logging.info("Retrieved %s chunks from database", len(results))

        return [r[0] for r in results]

    except Exception as e:
        logging.error("Error during retrieval: %s", str(e))
        return []

    finally:
        if cur:
            cur.close()
        if conn:
            release_connection(conn)

def _is_retryable_error(err: Exception) -> bool:
    name = err.__class__.__name__.lower()
    if "ratelimit" in name or "resourceexhausted" in name:
        return True
    if getattr(err, "status_code", None) == 429:
        return True
    return False

def generate_answer(query: str):
    """
    Full RAG Pipeline:
    1. Retrieve chunks
    2. Build prompt safely
    3. Call LLM with retry mechanism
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
            logging.info(f"Calling LLM (Attempt {attempt+1})...")

            response = chat_llm.invoke(prompt)

            logging.info("LLM response received successfully.")
            return response.content, context_chunks

        except Exception as e:
            if _is_retryable_error(e):
                wait_time = 2 ** attempt
                logging.warning(f"Rate limit hit. Retrying in {wait_time}s...")
                time.sleep(wait_time)
                continue

            logging.error(f"LLM error: {str(e)}")
            return "System error occurred while generating response.", []

    return "System busy. Please try again later.", []


# -------------------------------------------------------
# RAGAS Evaluation Function
# -------------------------------------------------------

def evaluate_rag(query, generated_answer, retrieved_contexts, ground_truth):

    logging.info("Starting RAGAS evaluation...")

    # Build RAGAS dataset
    data = {
        "question": [query],
        "answer": [generated_answer],
        "contexts": [retrieved_contexts],
        "reference": [ground_truth]
    }

    dataset = Dataset.from_dict(data)

    logging.info("Dataset created: %s", dataset)

    # Initialize metrics (ragas 0.4.x expects Metric instances)
    metrics = [
        _faithfulness,
        _answer_relevancy,
        _context_precision,
        _context_recall
    ]

    # Run evaluation (pass llm/embeddings so ragas can initialize metrics)
    result = evaluate(
        dataset,
        metrics=metrics,
        llm=chat_llm,
        embeddings=embeddings_model
    )

    logging.info("RAGAS evaluation completed")

    print("\n===== RAGAS METRICS =====")
    print("Faithfulness:", result["faithfulness"])
    print("Answer Relevancy:", result["answer_relevancy"])
    print("Context Precision:", result["context_precision"])
    print("Context Recall:", result["context_recall"])
    print("=========================\n")

    return result

if __name__ == "__main__":

    user_query = "What is the ongoing mission for you as the product manager?"

    ground_truth_answer = "Backlog refinement is meant to be an ongoing mission for you as the product manager."

    # Generate answer from RAG
    answer, context_chunks = generate_answer(user_query)

    print("\nGenerated Answer:\n", answer)

    # Run RAGAS evaluation
    eval_result = evaluate_rag(
        user_query,
        answer,
        context_chunks,
        ground_truth_answer
    )

    print("\nRAGAS Evaluation Result:")
    print(eval_result)
