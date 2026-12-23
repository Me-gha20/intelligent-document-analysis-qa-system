
from pdf_processor import extract_text
from text_chunker import split_text
from embedding_generator import generate_embeddings

pdf_path = "documents/Company_Knowledge.pdf"

text = extract_text(pdf_path)

chunks = split_text(text)

embeddings = generate_embeddings(chunks)

print("Embeddings generated successfully!")

print("Number of chunks:", len(chunks))

print("Embedding shape:", embeddings.shape)

print(embeddings)
