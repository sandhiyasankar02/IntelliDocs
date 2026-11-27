
import os
from vector_store import save_vector_store
from document_loader import load_pdf
from IntelliDocs.src.test_chunker import create_chunks
from embedder import create_embeddings

folder_path = "data/sample_pdfs"

all_pages = []

for filename in os.listdir(folder_path):

    if filename.endswith(".pdf"):

        file_path = os.path.join(folder_path, filename)

        pages = load_pdf(file_path)

        all_pages.extend(pages)

chunks = create_chunks(all_pages)

embeddings, model = create_embeddings(chunks)

print("Total chunks:", len(chunks))

print("Embedding shape:", embeddings.shape)

print("\nFirst embedding:")

print(embeddings[0].toarray())
save_vector_store(chunks, embeddings, model)
