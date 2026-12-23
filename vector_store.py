import faiss
import numpy as np


def create_vector_store(embeddings):

    embeddings = np.array(
        embeddings,
        dtype="float32"
    )

    # Normalize embeddings
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]

    # Create cosine similarity index
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    print("FAISS vector database created!")
    print("Total vectors:", index.ntotal)

    return index