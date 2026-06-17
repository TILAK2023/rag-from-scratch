from sentence_transformers import SentenceTransformer
from numpy import ndarray


def embed_chunks(
    chunks: list[str],
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 32,
    show_progress: bool = False,
) -> list[ndarray]:

    if not chunks:
        print("No chunks found. Check your chunker.")
        return []

    model = SentenceTransformer(model_name)

    embeddings = model.encode(
        chunks,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )

    print(f"Embedded {len(chunks)} chunks | shape: {embeddings[0].shape}")
    return list(embeddings)
