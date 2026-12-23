
import faiss
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def retrieve_documents(
    query,
    chunks,
    index,
    chunk_sources,
    top_k=4,
    threshold=0.30
):

    # Convert question into embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    ).astype("float32")

    faiss.normalize_L2(query_embedding)

    # Search FAISS database
    scores, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    results = []

    print("\n========== RETRIEVAL RESULTS ==========")

    for score, i in zip(scores[0], indices[0]):

        if i == -1:
            continue

        print("\nChunk:", i + 1)
        print("Similarity Score:", round(float(score), 4))

        if score >= threshold:

            results.append({
                "text": chunks[i],
                "source": chunk_sources[i],
                "score": float(score)
            })

            print("Status: Relevant")

        else:
            print("Status: Not Relevant")

    return results
