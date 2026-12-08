
import argparse

from pathlib import Path

from src.pdf_upload_indexer import index_pdf_file


def main():

    parser = argparse.ArgumentParser(
        description="Add a PDF to the Enterprise RAG knowledge base."
    )

    parser.add_argument(
        "--file",
        required=True,
        help="Path to the PDF file."
    )

    parser.add_argument(
        "--language",
        required=True,
        choices=["english", "hindi"],
        help="Language of the PDF."
    )

    args = parser.parse_args()

    pdf_path = Path(args.file)

    print("=" * 60)
    print("ADDING PDF TO ENTERPRISE RAG KNOWLEDGE BASE")
    print("=" * 60)

    result = index_pdf_file(
        pdf_path=pdf_path,
        language=args.language
    )

    print("\nResult:")
    print("Filename:", result["filename"])
    print("Chunks:", result["chunks"])
    print("Message:", result["message"])

    if result["already_indexed"]:
        print("\nThis PDF was already indexed.")
    else:
        print("Pages:", result["pages"])
        print("Language:", result["language"])

    print("\nPDF indexing completed.")


if __name__ == "__main__":
    main()
