
import os
from document_loader import load_pdf

folder_path = "data/sample_pdfs"

for filename in os.listdir(folder_path):

    if filename.endswith(".pdf"):

        file_path = os.path.join(folder_path, filename)

        pages = load_pdf(file_path)

        print("\nPDF:", filename)
        print("Total pages:", len(pages))

        for page in pages:
            print("\nPage:", page["page"])
            print(page["text"][:300])
