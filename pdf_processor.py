
import os
from pypdf import PdfReader


def extract_text(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


def extract_all_pdfs(folder_path):

    all_documents = []

    for filename in os.listdir(folder_path):

        if filename.lower().endswith(".pdf"):

            pdf_path = os.path.join(folder_path, filename)

            print(f"\nProcessing PDF: {filename}")

            text = extract_text(pdf_path)

            if text.strip():

                all_documents.append({
                    "filename": filename,
                    "text": text
                })

                print("PDF processed successfully!")

            else:
                print("No readable text found.")

    return all_documents
