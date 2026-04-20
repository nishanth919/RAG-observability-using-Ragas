import os
import streamlit as st
import uuid
from utils import extract_text_from_pdf, chunk_text
from embeddings import generate_embeddings
from db import insert_embeddings
from rag import generate_answer_with_context, evaluate_rag

st.set_page_config(page_title="Enterprise DocChat", layout="wide")
st.title("🧠 Enterprise DocChat (Gemini + pgvector)")

tab1, tab2 = st.tabs(["Upload Document", "Ask Question"])

with tab1:
    uploaded_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])

    if uploaded_file:
        if uploaded_file.type == "application/pdf": 
            text = extract_text_from_pdf(uploaded_file)
        else:
            text = uploaded_file.read().decode("utf-8")

        if st.button("Store Document"):
            with st.spinner("Processing..."):
                document_id = str(uuid.uuid4())
                chunks = list(chunk_text(text))
                embeddings = generate_embeddings(chunks)

                records = [
                    (
                        document_id,
                        uploaded_file.name,
                        idx,
                        chunk,
                        {"source": uploaded_file.name},
                        embedding
                    )
                    for idx, (chunk, embedding)
                    in enumerate(zip(chunks, embeddings))
                ]

                insert_embeddings(records)
                st.success("Document stored successfully!")

with tab2:
    query = st.text_input("Ask your question")
    run_ragas_default = os.getenv("RAGAS_EVAL_EVERY_CALL", "0").strip() == "1"
    run_ragas = st.checkbox("Run RAGAS evaluation (slower)", value=run_ragas_default)
    ground_truth = ""
    if run_ragas:
        ground_truth = st.text_area(
            "Ground truth / reference answer (optional; required for context precision/recall)",
            height=120,
        )

    if st.button("Ask"):
        with st.spinner("Thinking..."):
            answer, contexts = generate_answer_with_context(query)
            st.markdown("### Gemini Response")
            st.write(answer)

            if run_ragas:
                with st.spinner("Running RAGAS..."):
                    result = evaluate_rag(
                        user_input=query,
                        response=answer,
                        retrieved_contexts=contexts,
                        reference=ground_truth.strip() or None,
                    )
                st.markdown("### RAGAS Metrics")
                st.write(result.to_pandas())
