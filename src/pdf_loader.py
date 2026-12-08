
import fitz

from pathlib import Path
from typing import Dict, List


def detect_language_folder(pdf_path: Path) -> str:
    """Get the language label from the parent folder."""
    folder_name = pdf_path.parent.name.lower()

    if folder_name == "hindi":
        return "hindi"

    return "english"


def clean_page_text(text: str) -> str:
    """Normalize whitespace without damaging Unicode text."""
    lines = [line.strip() for line in text.splitlines()]

    cleaned_lines = [
        line for line in lines
        if line
    ]

    return "\n".join(cleaned_lines)


def extract_pdf(pdf_path: Path) -> List[Dict]:
    """
    Extract text from a PDF, preserving page metadata.

    Page numbers in the output start at 1.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file does not exist: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            f"Unsupported file type: {pdf_path.name}"
        )

    extracted_pages = []

    try:
        with fitz.open(pdf_path) as document:

            if document.is_encrypted:
                raise ValueError(
                    f"Encrypted PDF cannot be processed: "
                    f"{pdf_path.name}"
                )

            for page_index, page in enumerate(document):

                raw_text = page.get_text("text")
                cleaned_text = clean_page_text(raw_text)

                page_record = {
                    "text": cleaned_text,
                    "source": pdf_path.name,
                    "page": page_index + 1,
                    "language": detect_language_folder(
                        pdf_path
                    ),
                }

                extracted_pages.append(page_record)

    except Exception as error:
        raise RuntimeError(
            f"Failed to extract {pdf_path.name}: {error}"
        ) from error

    return extracted_pages
