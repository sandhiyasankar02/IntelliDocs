
import os

from document_loader import load_pdf
from IntelliDocs.src.test_chunker import create_chunks

folder_path = "data/sample_pdfs"

all_pages = []

for filename in os.listdir(folder_path):

    if filename.endswith(".pdf"):

        file_path = os.path.join(folder_path, filename)

        pages = load_pdf(file_path)

        all_pages.extend(pages)

chunks = create_chunks(all_pages)

print("Total pages:", len(all_pages))
print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks[:5]):

    print("\nChunk:", i + 1)
    print("Source:", chunk["source"])
    print("Page:", chunk["page"])
    print("Text:", chunk["text"][:150])
