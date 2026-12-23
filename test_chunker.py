

from pdf_processor import extract_text
from text_chunker import split_text

pdf_path = "documents/Company_Knowledge.pdf"

text = extract_text(pdf_path)

chunks = split_text(text)

for i, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {i}:")
    print(chunk)
