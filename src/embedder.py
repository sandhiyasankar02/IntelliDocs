
from sklearn.feature_extraction.text import TfidfVectorizer


def create_embeddings(chunks):

    if not chunks:
        raise ValueError("No document chunks available.")

    texts = [chunk["text"] for chunk in chunks]

    model = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=30000
    )

    embeddings = model.fit_transform(texts)

    return embeddings, model
