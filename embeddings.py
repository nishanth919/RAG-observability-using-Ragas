import logging
import os

from config import PROJECT_ID, REGION


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def _build_embeddings_model():
    active_llm = os.getenv("activeLLM", "Vertex").strip().lower()

    if active_llm in ("vertex", "vertexai"):
        import vertexai
        from langchain_google_vertexai import VertexAIEmbeddings

        embedding_model_id = os.getenv(
            "VERTEX_EMBED_MODEL_ID",
            os.getenv("RAGAS_EMBED_MODEL_ID", "text-embedding-005")
        )
        os.environ["GOOGLE_CLOUD_PROJECT"] = PROJECT_ID
        os.environ["GOOGLE_CLOUD_REGION"] = REGION
        vertexai.init(project=PROJECT_ID, location=REGION)
        return VertexAIEmbeddings(model_name=embedding_model_id)

    from langchain_openai import OpenAIEmbeddings

    embedding_model_id = os.getenv("OPENAI_EMBED_MODEL_ID", "text-embedding-3-small")
    return OpenAIEmbeddings(model=embedding_model_id)


def generate_embeddings(texts, embeddings_model=None):
    # Backwards-compatible name used by app.py for document chunks.
    model = embeddings_model or _build_embeddings_model()
    logging.info(f"Generating embeddings for {len(texts)} texts using model: {model}")
    return model.embed_documents(texts)


def generate_query_embedding(text, embeddings_model=None):
    model = embeddings_model or _build_embeddings_model()
    return model.embed_query(text)
