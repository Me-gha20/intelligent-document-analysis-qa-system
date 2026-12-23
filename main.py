
import pickle
import faiss

from pdf_processor import extract_all_pdfs
from text_chunker import split_text
from embedding_generator import generate_embeddings
from vector_store import create_vector_store
from retriever import retrieve_documents
from llm_generator import generate_answer


# STEP 1: Read all PDFs
documents = extract_all_pdfs("documents")

if not documents:
    print("No readable PDF documents found.")
    exit()


# STEP 2: Create chunks and track PDF sources
chunks = []
chunk_sources = []

for document in documents:

    document_chunks = split_text(document["text"])

    chunks.extend(document_chunks)

    chunk_sources.extend(
        [document["filename"]] * len(document_chunks)
    )

print("\nTotal PDFs:", len(documents))
print("Total chunks:", len(chunks))


# STEP 3: Save chunks and source information
with open("document_chunks.pkl", "wb") as file:

    pickle.dump(
        {
            "chunks": chunks,
            "sources": chunk_sources
        },
        file
    )


# STEP 4: Generate embeddings
embeddings = generate_embeddings(chunks)


# STEP 5: Create FAISS database
index = create_vector_store(embeddings)


# STEP 6: Save FAISS index
faiss.write_index(index, "faiss_index.bin")


# STEP 7: Ask question
query = input("\nAsk your question: ")


# STEP 8: Retrieve relevant documents
results = retrieve_documents(
    query,
    chunks,
    index,
    chunk_sources
)


# STEP 9: Generate answer
if not results:

    print("\nNo relevant information found.")

else:

    context = "\n".join(
        result["text"] for result in results
    )

    print("\n========== RETRIEVED CONTEXT ==========")
    print(context)
    print("=======================================")

    answer = generate_answer(query, context)

    print("\n========== RAG ANSWER ==========")
    print(answer)

    # Display source PDF names
    print("\n========== SOURCE DOCUMENTS ==========")

    source_files = list(
        dict.fromkeys(
            result["source"] for result in results
        )
    )

    for filename in source_files:
        print(filename)

    print("=======================================")
