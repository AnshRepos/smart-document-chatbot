"""
preprocessing.py — Text Cleaning & Chunking Module
====================================================
Cleans raw extracted text and splits it into overlapping chunks
for embedding and retrieval. Chunking strategy is critical for
RAG (Retrieval-Augmented Generation) performance.
"""

import re
from typing import List


def clean_text(text: str) -> str:
    """
    Clean and normalize raw text extracted from documents.

    Performs the following operations:
    1. Replace multiple whitespace/newlines with single spaces
    2. Remove non-printable/control characters (except newlines)
    3. Fix common encoding artifacts
    4. Strip leading/trailing whitespace

    Args:
        text: Raw text extracted from a document.

    Returns:
        str: Cleaned, normalized text.
    """
    # Remove null bytes and control characters (keep newlines and tabs)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Fix common PDF encoding artifacts (unicode replacements)
    # These characters sometimes appear when PDFs are extracted
    replacements = {
        "\u2019": "'",    # right single quotation mark
        "\u201c": '"',    # left double quotation mark
        "\u201d": '"',    # right double quotation mark
        "\u2014": "--",   # em dash
        "\u2013": "-",    # en dash
        "\u2022": "* ",   # bullet point
        "\ufb01": "fi",   # fi ligature
        "\ufb02": "fl",   # fl ligature
        "\u2018": "'",    # left single quotation mark
    }
    for old_char, new_char in replacements.items():
        text = text.replace(old_char, new_char)


    # Collapse multiple whitespace (spaces, tabs) into single space
    text = re.sub(r"[ \t]+", " ", text)

    # Collapse multiple newlines into double newline (preserve paragraph breaks)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip leading/trailing whitespace from each line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Final trim
    text = text.strip()

    return text


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    """
    Split text into fixed-size chunks with overlap for RAG retrieval.

    WHY CHUNKING IS IMPORTANT:
    --------------------------
    LLMs have limited context windows, and embedding models work best with
    smaller, focused passages. Chunking breaks a large document into manageable
    pieces that can be individually embedded and retrieved.

    WHY OVERLAP IS IMPORTANT:
    -------------------------
    Without overlap, a sentence or idea that spans the boundary between two
    chunks would be split, making it impossible to retrieve the full context.
    Overlap ensures that boundary content appears in at least two chunks,
    so the retriever can always find the complete passage.

    Example with chunk_size=100, overlap=20:
        Chunk 1: characters 0-99
        Chunk 2: characters 80-179   (overlaps 20 chars with chunk 1)
        Chunk 3: characters 160-259  (overlaps 20 chars with chunk 2)

    Args:
        text: The cleaned text to chunk.
        chunk_size: Maximum number of characters per chunk (default: 1000).
        chunk_overlap: Number of overlapping characters between consecutive chunks (default: 200).

    Returns:
        List[str]: A list of text chunks.

    Raises:
        ValueError: If chunk_size <= 0 or chunk_overlap >= chunk_size.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    # If the text is shorter than one chunk, return it as a single chunk
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    chunks = []
    start = 0

    while start < len(text):
        # Extract a window of chunk_size characters
        end = start + chunk_size

        # Get the chunk text
        chunk = text[start:end]

        # Try to break at a sentence boundary (period, newline) to keep chunks coherent
        # Only do this if we're not at the end of the text
        if end < len(text):
            # Look for the last sentence-ending punctuation in the chunk
            last_period = chunk.rfind(". ")
            last_newline = chunk.rfind("\n")
            break_point = max(last_period, last_newline)

            # Only use the break point if it's in the latter half of the chunk
            # (to avoid very short chunks)
            if break_point > chunk_size // 2:
                chunk = chunk[: break_point + 1]
                end = start + break_point + 1

        # Add chunk if it has meaningful content
        stripped_chunk = chunk.strip()
        if stripped_chunk:
            chunks.append(stripped_chunk)

        # Move the start forward by (chunk length - overlap)
        # This creates the overlapping window
        step = max(end - start - chunk_overlap, 1)
        start += step

    return chunks


def get_document_stats(text: str, chunks: List[str]) -> dict:
    """
    Compute useful statistics about the document and its chunks.

    Args:
        text: The full cleaned document text.
        chunks: The list of text chunks.

    Returns:
        dict: Statistics including character count, word count, and chunk info.
    """
    words = text.split()
    return {
        "total_characters": len(text),
        "total_words": len(words),
        "total_chunks": len(chunks),
        "avg_chunk_size": round(sum(len(c) for c in chunks) / max(len(chunks), 1)),
        "min_chunk_size": min(len(c) for c in chunks) if chunks else 0,
        "max_chunk_size": max(len(c) for c in chunks) if chunks else 0,
    }
