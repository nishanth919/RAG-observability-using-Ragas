# -------------------------------------------------------
# RAGAS + Vertex AI Setup
# -------------------------------------------------------

import os
import time
import warnings
import logging
import importlib
import litellm
from datasets import Dataset
from ragas import evaluate
from ragas.llms import llm_factory
from google.api_core.exceptions import ResourceExhausted
import vertexai
from vertexai.generative_models import GenerativeModel

from config import PROJECT_ID, REGION
from db import get_connection, release_connection
from embeddings import generate_embeddings
from langchain_google_vertexai import VertexAIEmbeddings

# -------------------------------------------------------
# Logging Configuration
# -------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logging.getLogger("litellm").setLevel(logging.WARNING)

# Reduce noisy warnings from dependencies
warnings.filterwarnings(
    "ignore",
    message="This feature is deprecated as of June 24, 2025*",
    module="vertexai"
)

# -------------------------------------------------------
# Vertex AI Configuration
# -------------------------------------------------------
config = {
    "project_id": PROJECT_ID,
    "location": REGION,
    # Use a widely available model name by default; can be overridden via env
    "chat_model_id": os.getenv("RAGAS_CHAT_MODEL_ID", "gemini-1.5-pro"),
    "embedding_model_id": os.getenv("RAGAS_EMBED_MODEL_ID", "text-embedding-005"),
}

# Set environment variables required by LiteLLM
os.environ["GOOGLE_CLOUD_PROJECT"] = config["project_id"]
os.environ["GOOGLE_CLOUD_REGION"] = config["location"]

# Initialize Vertex AI (used by Gemini SDK below)
vertexai.init(project=config["project_id"], location=config["location"])

# -------------------------------------------------------
# Model Auto-Selection (optional)
# -------------------------------------------------------
def _select_vertex_chat_model(candidates):
    for model_id in candidates:
        try:
            litellm.completion(
                model=f"vertex_ai/{model_id}",
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
                temperature=0
            )
            logging.info("Using Vertex chat model: %s", model_id)
            return model_id
        except Exception as e:
            logging.warning("Chat model not available: %s (%s)", model_id, str(e))
            continue
    raise RuntimeError(
        "No accessible Vertex chat model found. "
        "Set RAGAS_CHAT_MODEL_ID to a model you have access to."
    )

def _select_vertex_embedding_model(candidates):
    for model_id in candidates:
        try:
            litellm.embedding(
                model=f"vertex_ai/{model_id}",
                input=["ping"]
            )
            logging.info("Using Vertex embedding model: %s", model_id)
            return model_id
        except Exception as e:
            logging.warning("Embedding model not available: %s (%s)", model_id, str(e))
            continue
    raise RuntimeError(
        "No accessible Vertex embedding model found. "
        "Set RAGAS_EMBED_MODEL_ID to a model you have access to."
    )

if os.getenv("RAGAS_AUTO_SELECT_MODELS", "1") == "1":
    if "RAGAS_CHAT_MODEL_ID" not in os.environ:
        config["chat_model_id"] = _select_vertex_chat_model([
            "gemini-2.0-flash",
            "gemini-2.0-pro",
        ])
    if "RAGAS_EMBED_MODEL_ID" not in os.environ:
        config["embedding_model_id"] = _select_vertex_embedding_model([
            "text-embedding-005",
            "textembedding-gecko@003"
        ])

# Gemini model for answer generation (use the same model selected for eval)
gemini = GenerativeModel(config["chat_model_id"])

# -------------------------------------------------------
# Create RAGAS Evaluation LLM
# -------------------------------------------------------

vertex_llm = llm_factory(
    f"vertex_ai/{config['chat_model_id']}",
    provider="litellm",
    client=litellm.completion,
    interface="modern"
)

# -------------------------------------------------------
# Create RAGAS Embedding Model (LangChain wrapper)
# -------------------------------------------------------
vertex_embeddings = VertexAIEmbeddings(model_name=config["embedding_model_id"])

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
        llm=vertex_llm,
        embeddings=vertex_embeddings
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
