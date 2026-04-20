import streamlit as st
import psycopg2
from sentence_transformers import SentenceTransformer
import fitz  # PyMuPDF
import vertexai
from vertexai.preview.generative_models import GenerativeModel
import os
from dotenv import load_dotenv


load_dotenv(override=True)

# -------------------------------
# 🔐 Database Configuration
# -------------------------------
DB_CONFIG = {
    "host": "192.168.0.141",
    "port": 5434,
    "dbname": "dev4_merchant2_appdb",
    "user": "merchant_app",
    "password": "U@TclaBD4ROLhIpTUBuhEP&Oh@k0Mj3g@vudXejmApp@Mer"
}

# -------------------------------
# 🔑 Vertex AI Configuration
# -------------------------------
PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
REGION = os.environ.get("GOOGLE_CLOUD_REGION")

vertexai.init(project=PROJECT_ID, location=REGION)
gemini_model = GenerativeModel("gemini-2.5-pro")

# -------------------------------
# 🧩 Load Embedding Model (Cached)
# -------------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

# -------------------------------
# 🧱 Helper: Connect to DB
# -------------------------------
def get_connection():
    return psycopg2.connect(**DB_CONFIG)

# -------------------------------
# 📄 Extract text from PDF
# -------------------------------
def extract_text_from_pdf(uploaded_file):
    text = ""
    pdf = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    for page in pdf:
        text += page.get_text("text")
    return text

# -------------------------------
# ✂️ Chunking the text
# -------------------------------
def chunk_text(text, chunk_size=500):
    words = text.split()
    for i in range(0, len(words), chunk_size):
        yield " ".join(words[i:i + chunk_size])

# -------------------------------
# 💾 Insert document + embeddings
# -------------------------------
def insert_document(filename, chunks, embeddings):
    conn = get_connection()
    cur = conn.cursor()
    for idx, (chunk, vector) in enumerate(zip(chunks, embeddings)):
        cur.execute(
            "INSERT INTO v_documents (filename, chunk_index, content, embedding) VALUES (%s, %s, %s, %s)",
            (filename, idx, chunk, vector.tolist())
        )
    conn.commit()
    cur.close()
    conn.close()

# -------------------------------
# 🔍 Retrieve top matching chunks
# -------------------------------
def retrieve_similar_chunks(query, top_k=3):
    conn = get_connection()
    cur = conn.cursor()

    query_embedding = embedding_model.encode([query])[0].tolist()

    cur.execute("""
        SELECT content, embedding <=> %s::vector AS distance
        FROM v_documents
        ORDER BY distance ASC
        LIMIT %s;
    """, (query_embedding, top_k))

    results = cur.fetchall()
    cur.close()
    conn.close()

    return [r[0] for r in results]

# -------------------------------
# 💬 Generate answer with Gemini
# -------------------------------
def generate_rag_response(query):
    # print(f"[DEBUG1] Using serving_config: {serving_config}")
    context_chunks = retrieve_similar_chunks(query)
    context_text = "\n\n".join(context_chunks)

    prompt = f"""
    You are a document assistant. Use the below context to answer the user's query.
    If the context does not contain relevant information, say you don't have enough information.

    Context:
    {context_text}

    Question:
    {query}

    Answer:
    """

    response = gemini_model.generate_content(prompt)
    return response.text

# -------------------------------
# 🧠 Streamlit UI
# -------------------------------
st.set_page_config(page_title="DocChat - Gemini RAG", layout="wide")
st.title("🧠 DocChat: Gemini + pgvector + PostgreSQL")

# --- Tabs for Upload and Chat ---
tab1, tab2 = st.tabs(["📤 Upload Document", "💬 Ask a Question"])

# -------------------------------
# 📤 Document Upload Tab
# -------------------------------
with tab1:
    uploaded_file = st.file_uploader("Upload a PDF or TXT document", type=["pdf", "txt"])
    if uploaded_file:
        st.success(f"✅ Uploaded: {uploaded_file.name}")

        if uploaded_file.type == "application/pdf":
            text = extract_text_from_pdf(uploaded_file)
        else:
            text = uploaded_file.read().decode("utf-8")

        st.text_area("Extracted Text Preview", text[:1000], height=200)

        if st.button("🔹 Store Document in PostgreSQL"):
            with st.spinner("Processing and embedding document..."):
                chunks = list(chunk_text(text))
                embeddings = embedding_model.encode(chunks)
                insert_document(uploaded_file.name, chunks, embeddings)
                st.success("✅ Document stored successfully in pgvector!")

# -------------------------------
# 💬 RAG Q&A Tab
# -------------------------------
with tab2:
    user_query = st.text_input("Ask your question based on uploaded documents:")
    if st.button("Ask Gemini"):
        with st.spinner("Thinking..."):
            answer = generate_rag_response(user_query)
            st.markdown("### 💡 Gemini's Response")
            st.write(answer)