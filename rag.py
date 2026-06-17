import os
from dotenv import load_dotenv
load_dotenv()
from sentence_transformers import SentenceTransformer
from google import genai

from store import client, generate_ids

# reads the key from env, never hardcode this
# set it with: export GEMINI_API_KEY="your-key-here"
client_gemini = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

def retrieve(
    query: str,
    collection_name: str,
    top_k: int = 5,
    model_name: str = "all-MiniLM-L6-v2",
) -> list[dict]:

    model = SentenceTransformer(model_name)
    query_vec = model.encode(query).tolist()

    matches = client.query_points(
        collection_name=collection_name,
        query=query_vec,
        limit=top_k,
    )

    result = []
    for i in range(len(matches.points)):
        result.append({
            "score": matches.points[i].score,
            "text": matches.points[i].payload["text"],
            "doc_name": matches.points[i].payload["doc_name"],
            "chunk_index": matches.points[i].payload["chunk_index"],
        })

    return result


def fetch_window(
    point: dict,
    collection_name: str,
    window: int = 1,
) -> str:

    # schema of point:
    # "score": matches.points[i].score,
    # "text": matches.points[i].payload["text"],
    # "doc_name": matches.points[i].payload["doc_name"],
    # "chunk_index": matches.points[i].payload["chunk_index"]

    doc_name = point["doc_name"]
    chunk_index = point["chunk_index"]

    ids = []
    for idx in range(chunk_index - window, chunk_index + window + 1):
        if idx >= 0:
            ids.append(generate_ids(doc_name, idx))

    neighbors = client.retrieve(
        collection_name=collection_name,
        ids=ids,
        with_payload=True,
    )

    neighbors.sort(key=lambda p: p.payload["chunk_index"])

    texts = [p.payload["text"] for p in neighbors]

    context = f"source_name:{doc_name}\n\n" + "\n\n".join(texts)
    return context


def call_llm(prompt: str) -> str:
    response = client_gemini.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text


def rag(
    query: str,
    collection_name: str,
    top_k: int = 3,
) -> str:

    top_retrieve = retrieve(
        query=query,
        collection_name=collection_name,
        top_k=top_k,
    )

    contexts = []
    for point in top_retrieve:
        contexts.append(
            fetch_window(point, collection_name=collection_name)
        )

    context_final = "\n\n------------\n\n".join(contexts)

    prompt = f"""
You are a helpful assistant.

Use ONLY the provided context.

If the context does not contain enough information,
say that the answer could not be found in the provided documents.

Context:

{context_final}

Question:

{query}

Answer:
"""

    return call_llm(prompt)
