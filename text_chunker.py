

import re


def split_text(text, chunk_size=500):

    # Clean unnecessary spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Split text into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text)

    chunks = []
    current_chunk = ""

    for sentence in sentences:

        # Add sentence to current chunk
        if len(current_chunk) + len(sentence) <= chunk_size:

            current_chunk += " " + sentence

        else:

            if current_chunk.strip():
                chunks.append(current_chunk.strip())

            # Start a new chunk
            current_chunk = sentence

    # Add remaining text
    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks
