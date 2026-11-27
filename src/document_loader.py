
from pathlib import Path
from pypdf import PdfReader


def load_pdf(file_path):

    reader = PdfReader(file_path)
    pages = []

    document_name = Path(file_path).name

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            pages.append({
                "text": text.strip(),
                "source": str(file_path),
                "document_name": document_name,
                "page_number": page_number
            })

    return pages


def create_chunks(pages, chunk_size=800, overlap=150):

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk size or overlap.")

    chunks = []

    for page in pages:

        text = page["text"]
        start = 0

        while start < len(text):

            end = start + chunk_size

            chunks.append({
                "text": text[start:end],
                "source": page["source"],
                "document_name": page["document_name"],
                "page_number": page["page_number"]
            })

            start += chunk_size - overlap

    return chunks
