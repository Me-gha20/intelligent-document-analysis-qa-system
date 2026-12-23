
from sentence_transformers import SentenceTransformer

# Load the model only once
model = SentenceTransformer("all-MiniLM-L6-v2")

def generate_embeddings(chunks):

    embeddings = model.encode(
        chunks,
        batch_size=8,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    return embeddings
