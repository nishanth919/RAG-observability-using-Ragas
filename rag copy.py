import psycopg2
from db import get_connection, release_connection
from embeddings import generate_embeddings
from vertexai.preview.generative_models import GenerativeModel
import vertexai
from config import PROJECT_ID, REGION

vertexai.init(project=PROJECT_ID, location=REGION)
gemini = GenerativeModel("gemini-2.5-pro")

SIMILARITY_THRESHOLD = 0.75

def retrieve_chunks(query, top_k=3):
    conn = get_connection()
    cur = conn.cursor()

    query_embedding = generate_embeddings([query])[0]

    cur.execute("""
        SELECT content,
               embedding <=> %s::vector AS distance
        FROM v_documents
        WHERE embedding <=> %s::vector < %s
        ORDER BY distance
        LIMIT %s;
    """, (query_embedding, query_embedding, SIMILARITY_THRESHOLD, top_k))

    results = cur.fetchall()
    cur.close()
    release_connection(conn)

    return [r[0] for r in results]

def generate_answer(query):
    context_chunks = retrieve_chunks(query)
    context_text = "\n\n".join(context_chunks)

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

    response = gemini.generate_content(
        prompt,
        generation_config={
            "temperature": 0.2,
            "max_output_tokens": 1024
        }
    )

    return response.text
