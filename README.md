# RAG From Scratch

A complete Retrieval-Augmented Generation pipeline built from first principles, without LangChain or any RAG framework. Chunking, embedding, vector storage, retrieval, and generation are all implemented directly.

## Why from scratch

Frameworks like LangChain are great in production, but they hide the parts that actually matter for understanding how RAG works: how chunking boundaries are chosen, how dedup and re-ingestion are handled, how retrieved chunks get expanded into usable context. Building each piece directly made those tradeoffs visible instead of accepting framework defaults.

## How the chunker evolved

`chunker.py` keeps three versions in it, in order:

1. **Char level chunker** (`chunk_text`) - cuts text every `chunk_size` characters, walks back to the nearest space so it doesn't split a word in half. Works, but ignores actual sentence/paragraph structure.
2. **Sentence level chunker** (commented out, kept for reference) - splits on sentences with nltk, then greedily groups sentences together until hitting the size limit. Better, but hardcodes "sentence" as the only meaningful boundary, which breaks down for headers, bullet lists, code blocks.
3. **Recursive chunker** (`chunk_recursive` / `recursive_chunker`) - the final version. Tries the biggest separator first (paragraph), only falls down to the next separator (line, sentence, word, char) if a piece is still too big.

## What's interesting here

**The merge step.** A standard recursive splitter (including LangChain's `RecursiveCharacterTextSplitter`) recurses through separators and yields chunks in a single pass. It doesn't re-merge undersized fragments that land on either side of a separator boundary, so you end up with a lot of small chunks under your target size sitting next to each other. This version runs `merge_chunks()` after the full recursive split completes, once over the whole collected set of leaf chunks, gluing adjacent undersized pieces back toward `chunk_size`. That's what catches boundary cases the single-pass approach misses.

**Sentence window retrieval, not just top-k.** Instead of feeding the LLM only the exact chunks that matched the query embedding, `fetch_window()` pulls in neighboring chunks (by stored `chunk_index`) around each match. Gives the generation step more surrounding context than a single 500 character chunk usually carries.

**Idempotent ingestion.** Re-running `ingest()` on the same document doesn't create duplicates. `doc_exists()` checks for prior chunks under that filename and deletes them before re-inserting, so iterating on a document during development doesn't pollute the collection.

## Pipeline

```
text  ->  recursive_chunker()  ->  embed_chunks()  ->  Qdrant (ingest)
                                                              |
query ->  embed  ->  retrieve()  ->  fetch_window()  ->  call_llm()  ->  answer
```

## Files

| File | Responsibility |
|---|---|
| `chunker.py` | All three chunker versions, final one is `recursive_chunker` |
| `embedder.py` | Sentence transformer embedding generation |
| `store.py` | Qdrant collection management, dedup, ingestion |
| `rag.py` | Query embedding, retrieval, sentence window expansion, LLM call |
| `demo.ipynb` | End to end test on a fictional dataset with invented facts |

## Validation approach

`demo.ipynb` ingests a fictional company profile (Zephyr Analytics) with specific invented facts: release dates, dollar figures, benchmark scores, names, things no LLM could know from pretraining. Querying for these and getting correct answers back confirms the full chain (chunk -> embed -> store -> retrieve -> generate) is actually working, not the LLM answering from general knowledge.

## Stack

Python, sentence-transformers (`all-MiniLM-L6-v2`), Qdrant, Gemini 2.5 Flash

## Setup

```bash
pip install -r requirements.txt

# Qdrant needs to be running locally
docker run -p 6333:6333 qdrant/qdrant

# set your llm api key
export GEMINI_API_KEY="your-key-here"
```

```python
from store import ingest
from rag import rag

ingest(text=my_document, collection_name="docs", file_name="doc1.txt")
answer = rag("my question", collection_name="docs")
```

## What's next

- Hybrid search (BM25 + dense embeddings, fused via RRF)
- Reranking retrieved chunks before generation
- RAGAS based evaluation of retrieval quality
- Token based chunk length instead of character count
