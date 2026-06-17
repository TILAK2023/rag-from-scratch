import hashlib
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models

from chunker import recursive_chunker
from embedder import embed_chunks

client = QdrantClient(host="localhost", port=6333)


def generate_ids(text: str, index: int) -> int:
    # deterministic id from doc_name + chunk_index, so re ingesting the
    # same doc gives the same point ids instead of random ones
    hash_input = f"{text}_{index}"
    return int(hashlib.md5(hash_input.encode()).hexdigest()[:8], 16)


def collection_exists(collection_name: str) -> bool:
    return collection_name in [
        c.name for c in client.get_collections().collections
    ]


def doc_exists(file_name: str, collection_name: str) -> bool:
    points, _ = client.scroll(
        collection_name=collection_name,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_name",
                    match=models.MatchValue(value=file_name),
                )
            ]
        ),
        limit=1,
        with_payload=False,
        with_vectors=False,
    )
    return len(points) > 0


def ingest(
    text: str,
    collection_name: str,
    file_name: str,
    chunk_size: int = 500,
    overlap: int = 50,
    model_name: str = "all-MiniLM-L6-v2",
    separators: list[str] = None,
) -> dict:

    chunks = recursive_chunker(
        text=text,
        chunk_size=chunk_size,
        overlap=overlap,
        separators=separators,
    )

    embeddings = embed_chunks(chunks=chunks, model_name=model_name)

    # check if embeddings are list then keep them, if array, make them list
    embeddings = [e.tolist() if isinstance(e, np.ndarray) else e for e in embeddings]

    if not collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=len(embeddings[0]),
                distance=models.Distance.COSINE,
            ),
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="doc_name",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    if doc_exists(collection_name=collection_name, file_name=file_name):
        # doc already there, delete old chunks before ingesting new ones
        # so we dont end up with duplicates after re running this
        client.delete(
            collection_name=collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_name",
                            match=models.MatchValue(value=file_name),
                        )
                    ]
                )
            ),
        )

    chunk_ids = []
    payload = []

    for i, chunk_text in enumerate(chunks):
        payload.append({
            "text": chunk_text,
            "doc_name": file_name,
            "chunk_index": i,
        })
        chunk_ids.append(generate_ids(file_name, i))

    client.upsert(
        collection_name=collection_name,
        points=models.Batch(
            ids=chunk_ids,
            vectors=embeddings,
            payloads=payload,
        ),
    )

    return {
        "collection": collection_name,
        "chunks_ingested": len(chunks),
        "doc_name": file_name,
    }
