
import pickle

with open("document_chunks.pkl", "rb") as f:
    data = pickle.load(f)

for i, chunk in enumerate(data["chunks"]):

    print("\nCHUNK", i + 1)
    print("SOURCE:", data["sources"][i])
    print(chunk)
    print("-" * 50)
