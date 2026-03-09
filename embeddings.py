# Option A – Enterprise Recommended (Vertex Embeddings)
# from vertexai.preview.language_models import TextEmbeddingModel
from vertexai.language_models import TextEmbeddingModel
# from vertexai.preview.language_models import 

import vertexai
from config import PROJECT_ID, REGION

vertexai.init(project=PROJECT_ID, location=REGION)

embedding_model = TextEmbeddingModel.from_pretrained("text-embedding-004")

def generate_embeddings(texts):
    embeddings = embedding_model.get_embeddings(texts)
    return [e.values for e in embeddings]



# Option B – Local MiniLM (384 dims)
# from sentence_transformers import SentenceTransformer

# model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# def generate_embeddings(texts):
#     return model.encode(texts, normalize_embeddings=True)