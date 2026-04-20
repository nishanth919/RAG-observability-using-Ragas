import os
import time
import logging

from config import PROJECT_ID, REGION
from db import get_connection, release_connection
from embeddings import generate_query_embedding


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


SIMILARITY_THRESHOLD = 0.75
MAX_CONTEXT_CHARS = 12000
MAX_RETRIES = 5


def _normalize_active_llm():
    active = os.getenv("activeLLM", "Vertex").strip().lower()
    if active in ("vertex", "vertexai"):
        return "vertex"
    if active in ("openai",):
        return "openai"
    raise ValueError(f"Invalid activeLLM. Use 'OpenAI' or 'Vertex'. Got: {os.getenv('activeLLM')}")


def _build_llm_and_embeddings():
    active = _normalize_active_llm()

    if active == "vertex":
        import vertexai
        from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings

        chat_model_id = os.getenv("VERTEX_CHAT_MODEL_ID", os.getenv("RAGAS_CHAT_MODEL_ID", "gemini-1.5-pro"))
        embedding_model_id = os.getenv("VERTEX_EMBED_MODEL_ID", os.getenv("RAGAS_EMBED_MODEL_ID", "text-embedding-005"))

        os.environ["GOOGLE_CLOUD_PROJECT"] = PROJECT_ID
        os.environ["GOOGLE_CLOUD_REGION"] = REGION
        vertexai.init(project=PROJECT_ID, location=REGION)

        chat_llm = ChatVertexAI(
            model=chat_model_id,
            temperature=0.2,
            max_output_tokens=512,
        )
        embeddings = VertexAIEmbeddings(model_name=embedding_model_id)
        return chat_llm, embeddings

    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    # Keep defaults lightweight; can be overridden in .env
    chat_model_id = os.getenv("OPENAI_CHAT_MODEL_ID", "gpt-4o-mini")
    embedding_model_id = os.getenv("OPENAI_EMBED_MODEL_ID", "text-embedding-3-small")

    chat_llm = ChatOpenAI(
        model=chat_model_id,
        temperature=0.2,
        max_tokens=512,
    )
    embeddings = OpenAIEmbeddings(model=embedding_model_id)
    return chat_llm, embeddings


_CHAT_LLM, _EMBEDDINGS = _build_llm_and_embeddings()


def _is_retryable_error(err: Exception) -> bool:
    name = err.__class__.__name__.lower()
    if "ratelimit" in name or "resourceexhausted" in name:
        return True
    if getattr(err, "status_code", None) == 429:
        return True
    return False


def retrieve_chunks(query: str, top_k: int = 3):
    conn = None
    cur = None

    try:
        conn = get_connection()
        cur = conn.cursor()

        logging.info("Generating embedding for query...")
        query_embedding = generate_query_embedding(query, _EMBEDDINGS)

        logging.info("Executing similarity search in PGVector...")
        cur.execute(
            """
            SELECT content,
                   embedding <=> %s::vector AS distance
            FROM v_documents
            WHERE embedding <=> %s::vector < %s
            ORDER BY distance
            LIMIT %s;
            """,
            (query_embedding, query_embedding, SIMILARITY_THRESHOLD, top_k),
        )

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


def generate_answer(query: str) -> str:
    answer, _contexts = generate_answer_with_context(query)
    return answer


def generate_answer_with_context(query: str):
    logging.info("Starting RAG pipeline...")

    context_chunks = retrieve_chunks(query)
    if not context_chunks:
        logging.warning("No relevant documents found.")
        return "Information not available in documents", []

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

    for attempt in range(MAX_RETRIES):
        try:
            logging.info("Calling LLM (Attempt %s)...", attempt + 1)
            response = _CHAT_LLM.invoke(prompt)
            return response.content, context_chunks

        except Exception as e:
            if _is_retryable_error(e):
                wait_time = 2 ** attempt
                logging.warning("Rate limit hit. Retrying in %ss...", wait_time)
                time.sleep(wait_time)
                continue

            logging.error("LLM error: %s", str(e))
            return "System error occurred while generating response.", []

    return "System busy. Please try again later.", []


def evaluate_rag(user_input: str, response: str, retrieved_contexts: list, reference: str | None = None):
    """
    Optional: runs RAGAS evaluation for a single RAG turn.
    Kept lazy so Streamlit app startup doesn't pull in evaluator deps unless needed.
    """
    from datasets import Dataset
    from ragas import evaluate
    import importlib

    # RAGAS 0.4.x expects these canonical column names (or a column_map).
    data = {
        "user_input": [user_input],
        "response": [response],
        "retrieved_contexts": [retrieved_contexts],
    }
    if reference:
        data["reference"] = [reference]
    dataset = Dataset.from_dict(data)

    faithfulness = importlib.import_module("ragas.metrics._faithfulness").faithfulness
    answer_relevancy = importlib.import_module("ragas.metrics._answer_relevance").answer_relevancy
    context_precision = importlib.import_module("ragas.metrics._context_precision").context_precision
    context_recall = importlib.import_module("ragas.metrics._context_recall").context_recall

    metrics = [faithfulness, answer_relevancy]
    if reference:
        metrics.extend([context_precision, context_recall])

    return evaluate(
        dataset,
        metrics=metrics,
        llm=_CHAT_LLM,
        embeddings=_EMBEDDINGS,
        show_progress=False,
    )
