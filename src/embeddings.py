"""
embeddings.py — Vector Embedding & FAISS Storage Module
========================================================
Converts text chunks into dense vector embeddings using OpenAI's
embedding model, and stores them in a FAISS vector index for
efficient similarity search.

HOW EMBEDDINGS WORK:
--------------------
Text embeddings are dense numerical vectors (e.g., 1536 dimensions for
OpenAI's ada-002) that capture the semantic meaning of text. Texts with
similar meanings will have vectors that are close together in the
high-dimensional space, enabling "semantic search" — finding relevant
passages even when exact keywords don't match.

WHY FAISS:
----------
FAISS (Facebook AI Similarity Search) is an optimized library for
efficient similarity search over dense vectors. It uses indexing
structures (like IVF, HNSW) to avoid brute-force comparison against
every vector, making retrieval fast even with millions of chunks.
"""

import os
from typing import List, Optional
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def get_embedding_model(api_key: Optional[str] = None) -> OpenAIEmbeddings:
    """
    Initialize and return the OpenAI embedding model.

    Uses 'text-embedding-ada-002' which produces 1536-dimensional vectors.
    This model offers a good balance between quality and cost.

    Args:
        api_key: Optional OpenAI API key override. If not provided,
                 falls back to the OPENAI_API_KEY environment variable.

    Returns:
        OpenAIEmbeddings: Configured embedding model instance.

    Raises:
        ValueError: If no API key is available.
    """
    key = api_key or os.getenv("OPENAI_API_KEY")

    if not key or key == "your-openai-api-key-here":
        raise ValueError(
            "OpenAI API key not found. Please set OPENAI_API_KEY in your .env file "
            "or provide it in the sidebar."
        )

    return OpenAIEmbeddings(
        openai_api_key=key,
        model="text-embedding-ada-002",
    )


def create_vector_store(
    chunks: List[str], api_key: Optional[str] = None
) -> FAISS:
    """
    Create a FAISS vector store from text chunks.

    Process:
    1. Initialize the embedding model
    2. Convert each text chunk into a 1536-dim vector
    3. Build a FAISS index for fast nearest-neighbor search

    The FAISS index uses L2 (Euclidean) distance by default via LangChain,
    which is equivalent to cosine similarity for normalized vectors.

    Args:
        chunks: List of text chunks to embed.
        api_key: Optional OpenAI API key override.

    Returns:
        FAISS: A FAISS vector store ready for similarity search.

    Raises:
        ValueError: If chunks list is empty or API key is missing.
    """
    if not chunks:
        raise ValueError("No text chunks provided. Please upload a valid document.")

    embedding_model = get_embedding_model(api_key)

    # Create the FAISS vector store from the text chunks
    # Each chunk is embedded and indexed for retrieval
    vector_store = FAISS.from_texts(
        texts=chunks,
        embedding=embedding_model,
    )

    return vector_store


def save_vector_store(vector_store: FAISS, path: str = "faiss_index") -> None:
    """
    Save the FAISS vector store to disk for persistence.

    This avoids re-embedding documents on every app restart,
    saving both time and API costs.

    Args:
        vector_store: The FAISS vector store to save.
        path: Directory path to save the index to.
    """
    vector_store.save_local(path)


def load_vector_store(
    path: str = "faiss_index", api_key: Optional[str] = None
) -> FAISS:
    """
    Load a previously saved FAISS vector store from disk.

    Args:
        path: Directory path where the index was saved.
        api_key: Optional OpenAI API key override.

    Returns:
        FAISS: The loaded vector store.

    Raises:
        FileNotFoundError: If the index directory doesn't exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved vector store found at '{path}'.")

    embedding_model = get_embedding_model(api_key)

    return FAISS.load_local(
        path,
        embeddings=embedding_model,
        allow_dangerous_deserialization=True,
    )
