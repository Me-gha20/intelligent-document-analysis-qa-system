import faiss

from pdf_processor import extract_text
from text_chunker import split_text
from embedding_generator import generate_embeddings
from vector_store import create_vector_store

# Step 1: Read PDF
pdf_path = "documents/Company_Knowledge.pdf"
text = extract_text(pdf_path)

# Step 2: Split text into chunks
chunks = split_text(text)

# Step 3: Generate embeddings
embeddings = generate_embeddings(chunks)

# Step 4: Create FAISS vector database
index = create_vector_store(embeddings)

# Step 5: Save FAISS index
faiss.write_index(index, "faiss_index.bin")

print("FAISS index saved successfully!")
print("Total chunks stored:", index.ntotal)