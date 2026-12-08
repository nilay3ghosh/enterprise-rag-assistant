
import json

from pathlib import Path

from src.config import (
    ENGLISH_PDF_DIR,
    HINDI_PDF_DIR,
    PAGES_JSONL,
    create_project_directories,
)

from src.pdf_loader import extract_pdf


def get_all_pdfs():
    """Find PDF files in both language folders."""
    pdf_files = []

    for folder in [
        ENGLISH_PDF_DIR,
        HINDI_PDF_DIR,
    ]:
        pdf_files.extend(folder.glob("*.pdf"))

    return sorted(pdf_files)


def main():
    create_project_directories()

    pdf_files = get_all_pdfs()

    if not pdf_files:
        print("No PDF files found.")
        print(f"Add PDFs inside: {ENGLISH_PDF_DIR}")
        print(f"Or inside: {HINDI_PDF_DIR}")
        return

    all_pages = []
    failed_files = []

    print(f"Found {len(pdf_files)} PDF file(s).")

    for pdf_path in pdf_files:

        print(f"\nProcessing: {pdf_path.name}")

        try:
            pages = extract_pdf(pdf_path)

            all_pages.extend(pages)

            non_empty_pages = sum(
                1 for page in pages if page["text"].strip()
            )

            print(f"Total pages: {len(pages)}")
            print(f"Pages containing text: {non_empty_pages}")

            if non_empty_pages == 0:
                print(
                    "WARNING: No selectable text found. "
                    "This PDF may require OCR."
                )

        except Exception as error:
            failed_files.append(pdf_path.name)
            print(f"ERROR: {error}")

    with PAGES_JSONL.open(
        "w",
        encoding="utf-8"
    ) as output_file:

        for page in all_pages:
            output_file.write(
                json.dumps(
                    page,
                    ensure_ascii=False
                ) + "\n"
            )

    print("\n========== INGESTION SUMMARY ==========")
    print(f"PDF files found: {len(pdf_files)}")
    print(f"Pages extracted: {len(all_pages)}")
    print(f"Failed files: {len(failed_files)}")
    print(f"Output file: {PAGES_JSONL}")

    if failed_files:
        print("\nFiles that failed:")
        for filename in failed_files:
            print(f"- {filename}")


if __name__ == "__main__":
    main()
