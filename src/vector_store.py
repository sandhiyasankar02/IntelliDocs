
import joblib
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIR = Path(__file__).resolve().parent.parent
VECTOR_STORE_PATH = PROJECT_DIR / "data" / "vector_store.pkl"


def save_vector_store(chunks, embeddings, model):

    VECTOR_STORE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    store = {
        "chunks": chunks,
        "embeddings": embeddings,
        "model": model
    }

    joblib.dump(store, VECTOR_STORE_PATH)

    print("Vector store saved successfully!")


def vector_store_exists():

    return VECTOR_STORE_PATH.exists()


def get_all_documents():

    if not vector_store_exists():
        return []

    store = joblib.load(VECTOR_STORE_PATH)

    return store["chunks"]


def retrieve_documents(question, top_k=5):

    if not vector_store_exists():
        return []

    store = joblib.load(VECTOR_STORE_PATH)

    chunks = store["chunks"]
    embeddings = store["embeddings"]
    model = store["model"]

    if not chunks:
        return []

    question_vector = model.transform([question])

    if question_vector.nnz == 0:
        return []

    similarities = cosine_similarity(
        question_vector,
        embeddings
    )[0]

    top_indices = similarities.argsort()[::-1][:top_k]

    results = []

    for index in top_indices:

        score = float(similarities[index])

        if score <= 0:
            continue

        chunk = chunks[index]

        results.append({
            "text": chunk.get("text", ""),
            "document_name": chunk.get(
                "document_name", "Unknown"
            ),
            "page_number": chunk.get("page_number"),
            "score": score
        })

    return results


def search_documents(question, top_k=5):

    results = retrieve_documents(question, top_k)

    if not results:
        print("No relevant information found.")
        return

    for result in results:

        print("\nDocument:", result["document_name"])
        print("Page:", result["page_number"])
        print("Similarity:", round(result["score"], 3))
        print(result["text"])
        print("-" * 50)
