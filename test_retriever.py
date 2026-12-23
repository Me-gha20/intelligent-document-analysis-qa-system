import pickle

from pdf_processor import extract_text
from text_chunker import split_text
from retriever import retrieve_documents

# Step 1: Read PDF
pdf_path = "documents/Company_Knowledge.pdf"
text = extract_text(pdf_path)

# Step 2: Split PDF text
chunks = split_text(text)

# Step 3: Ask a question
query = input("Enter your question: ")

# Step 4: Retrieve relevant information
results = retrieve_documents(query, chunks)

# Step 5: Display results
print("\nRelevant information:\n")

for i, result in enumerate(results, start=1):
    print(f"Result {i}:")
    print(result)
    print("-" * 50)
    