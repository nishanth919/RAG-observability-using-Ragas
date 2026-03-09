# RAG Chat App (PDF + Vertex AI + PGVector)

This project is a Retrieval-Augmented Generation (RAG) chatbot that lets users upload PDFs, ask questions, and get answers grounded in the uploaded documents. It also includes RAGAS evaluation metrics to measure answer quality.

**What We Achieved**
- End-to-end PDF ingestion and chunking
- Embedding generation and storage in PGVector
- Semantic retrieval for context grounding
- Answer generation with Vertex AI Gemini
- RAGAS evaluation with Faithfulness, Answer Relevancy, Context Precision, and Context Recall

**Chunking Method**
- Sentence-aware chunking with configurable `chunk_size` and `overlap`
- Preserves sentence boundaries and maintains continuity between chunks

**Retrieval Search Method**
- PGVector similarity search using the `<=>` distance operator
- Top-k retrieval with a similarity threshold filter
- **Cosine Distance**: In vector-enabled databases (like PostgreSQL with pgvector), `column_name <=> query_vector` computes the cosine distance between the stored vector and the query vector.
- **Vector Distance vs. Similarity**:
  - **Cosine Similarity** measures how similar two vectors are, ranging from `-1` to `1` (where `1` means identical direction).
  - **Cosine Distance** is the distance measure derived from cosine similarity.
  - **Relationship**: Lower `<=>` values mean higher similarity.

**Tech Stack (with versions)**
- Streamlit `1.50.0` (UI)
- PostgreSQL + PGVector (vector storage)
- PyMuPDF `1.26.4` (PDF parsing)
- Sentence-Transformers `5.1.1` (local embedding support where used)
- Google Vertex AI SDK `1.120.0` (Gemini + embeddings)
- RAGAS `0.4.3` (evaluation)
- LiteLLM `1.82.0` (LLM provider adapter)
- LangChain Google VertexAI `3.2.2` (embeddings wrapper)

## Setup

**1) Create and activate venv**
```bash
python -m venv venv
.\venv\Scripts\activate
```

**2) Install dependencies**
```bash
pip install -r requirements.txt
```

**3) Environment variables**
Create a `.env` file:
```
GOOGLE_CLOUD_PROJECT=your_project_id
GOOGLE_CLOUD_REGION=your_region

LANGCHAIN_PROJECT=rag-pdf-chat
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
```

## Run
```bash
streamlit run .\app.py
```

## RAGAS Evaluation
Run the evaluation script:
```bash
python .\rag-llm.py
```

If your Vertex AI project has limited model access, set:
```bash
$env:RAGAS_CHAT_MODEL_ID="gemini-2.0-flash"
$env:RAGAS_EMBED_MODEL_ID="text-embedding-005"
```

## Notes
- Ensure your PostgreSQL instance has PGVector enabled.
- Model availability depends on your Vertex AI project and region.
