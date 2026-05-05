"""
retriever.py — Semantic Retrieval Module
==========================================
Retrieves the most relevant text chunks from the FAISS vector store
based on a user's natural language query.

HOW SEMANTIC RETRIEVAL WORKS:
-----------------------------
1. The user's query is converted into an embedding vector (same model as indexing).
2. FAISS performs a nearest-neighbor search in the vector space.
3. The top-k chunks with the smallest distance (highest similarity) are returned.

This is fundamentally different from keyword search:
  - Keyword search: "What is ML?" would only match documents containing "ML"
  - Semantic search: "What is ML?" also matches "Machine learning is a subset of AI..."
    because the embedding vectors for these are close in semantic space.

COSINE SIMILARITY:
------------------
The similarity metric measures the cosine of the angle between two vectors.
  - cos(t) = 1.0 -> identical meaning
  - cos(t) = 0.0 -> unrelated
  - cos(t) < 0   -> opposite meaning (rare with text embeddings)

FAISS internally uses L2 distance, but for normalized vectors (which OpenAI
embeddings are), L2 distance and cosine similarity are monotonically related.
"""

from typing import List, Tuple
from langchain_community.vectorstores import FAISS


def get_relevant_chunks(
    vector_store: FAISS,
    query: str,
    k: int = 5,
) -> List[Tuple[str, float]]:
    """
    Retrieve the top-k most semantically similar chunks to the query.

    Uses FAISS similarity search with score to find the nearest neighbors
    of the query embedding in the vector space.

    Args:
        vector_store: The FAISS vector store containing document embeddings.
        query: The user's natural language question.
        k: Number of top chunks to retrieve (default: 5).

    Returns:
        List[Tuple[str, float]]: List of (chunk_text, similarity_score) tuples,
        ordered by relevance (most relevant first).
    """
    if not query.strip():
        return []

    # similarity_search_with_score returns (Document, score) tuples
    # Lower score = more similar (L2 distance)
    results = vector_store.similarity_search_with_score(query, k=k)

    # Extract text and scores
    chunks_with_scores = [
        (doc.page_content, round(float(score), 4))
        for doc, score in results
    ]

    return chunks_with_scores


def get_relevant_texts(
    vector_store: FAISS,
    query: str,
    k: int = 5,
) -> List[str]:
    """
    Retrieve only the text content of the top-k relevant chunks.

    Convenience wrapper around get_relevant_chunks that returns just
    the text strings without scores.

    Args:
        vector_store: The FAISS vector store containing document embeddings.
        query: The user's natural language question.
        k: Number of top chunks to retrieve (default: 5).

    Returns:
        List[str]: List of relevant text chunks, ordered by relevance.
    """
    results = get_relevant_chunks(vector_store, query, k)
    return [text for text, score in results]


def format_context(chunks: List[str]) -> str:
    """
    Format retrieved chunks into a single context string for the LLM prompt.

    Each chunk is numbered and separated by dividers for clarity.
    This formatting helps the LLM distinguish between different source
    passages and attribute its answer to specific parts.

    Args:
        chunks: List of retrieved text chunks.

    Returns:
        str: Formatted context string ready for prompt injection.
    """
    if not chunks:
        return "No relevant context found in the document."

    formatted_parts = []
    for i, chunk in enumerate(chunks, 1):
        formatted_parts.append(f"[Source {i}]\n{chunk}")

    return "\n\n---\n\n".join(formatted_parts)
