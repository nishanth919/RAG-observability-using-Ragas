# utils.py (Chunking + PDF)

import fitz
import re

def extract_text_from_pdf(uploaded_file):
    pdf = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    return "".join(page.get_text("text") for page in pdf)

def chunk_text_old(text, chunk_size=400, overlap=50):
    words = text.split()
    for i in range(0, len(words), chunk_size - overlap):
        yield " ".join(words[i:i + chunk_size])
        
def chunk_text(text, chunk_size=180, overlap=40):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    current = []
    current_len = 0

    for s in sentences:
        words = s.split()
        if current_len + len(words) > chunk_size and current:
            yield " ".join(current)
            overlap_words = " ".join(current).split()[-overlap:]
            current = overlap_words
            current_len = len(current)
        current.extend(words)
        current_len += len(words)

    if current:
        yield " ".join(current)
