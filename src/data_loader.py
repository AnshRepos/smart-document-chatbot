"""
data_loader.py — Document Loading Module
=========================================
Handles loading and text extraction from PDF and TXT files.
Supports Streamlit's UploadedFile objects for seamless integration.
"""

import PyPDF2
import io
from typing import Optional


def load_pdf(file) -> str:
    """
    Extract text content from a PDF file.

    Uses PyPDF2 to iterate through all pages and concatenate text.
    Handles multi-page PDFs and gracefully skips pages that fail to extract.

    Args:
        file: A file-like object (Streamlit UploadedFile or file path).

    Returns:
        str: The full extracted text from the PDF.
    """
    text = ""
    try:
        # Create a PDF reader from the uploaded file bytes
        pdf_reader = PyPDF2.PdfReader(file)
        total_pages = len(pdf_reader.pages)

        for page_num in range(total_pages):
            try:
                page = pdf_reader.pages[page_num]
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            except Exception as e:
                # Skip pages that fail to extract rather than crashing
                print(f"Warning: Could not extract text from page {page_num + 1}: {e}")
                continue

    except Exception as e:
        raise ValueError(f"Failed to read PDF file: {e}")

    if not text.strip():
        raise ValueError("No readable text found in the PDF. The file may be scanned/image-based.")

    return text


def load_txt(file) -> str:
    """
    Read text content from a TXT file.

    Handles multiple encodings (UTF-8 with fallback to latin-1) to
    gracefully manage files from different systems.

    Args:
        file: A file-like object (Streamlit UploadedFile or file path).

    Returns:
        str: The full text content of the file.
    """
    try:
        # Attempt UTF-8 first (most common encoding)
        content = file.read()
        if isinstance(content, bytes):
            try:
                text = content.decode("utf-8")
            except UnicodeDecodeError:
                # Fallback to latin-1 which can decode any byte sequence
                text = content.decode("latin-1")
        else:
            text = content
    except Exception as e:
        raise ValueError(f"Failed to read TXT file: {e}")

    if not text.strip():
        raise ValueError("The uploaded text file is empty.")

    return text


def load_document(file) -> str:
    """
    Dispatcher function that routes to the appropriate loader based on file type.

    Args:
        file: A Streamlit UploadedFile object with a .name attribute.

    Returns:
        str: Extracted text from the document.

    Raises:
        ValueError: If the file type is not supported (only PDF and TXT are allowed).
    """
    filename = file.name.lower()

    if filename.endswith(".pdf"):
        return load_pdf(file)
    elif filename.endswith(".txt"):
        return load_txt(file)
    else:
        raise ValueError(
            f"Unsupported file type: '{filename.split('.')[-1]}'. "
            "Please upload a PDF (.pdf) or Text (.txt) file."
        )
