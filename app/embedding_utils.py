# app/embedding_utils.py
from sentence_transformers import SentenceTransformer
from .config import get_settings

# Load the model once to be reused across requests
model = SentenceTransformer(get_settings().embedding_model_name)

def get_embedding(text: str) -> list[float]:
    """Generates a vector embedding for the given text."""
    embedding = model.encode(text)
    return embedding.tolist()
