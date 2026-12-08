
import json

from src.config import PAGES_JSONL, CHUNKS_JSONL
from src.text_cleaner import clean_text
from src.chunker import chunk_text


def process_documents():

    if not PAGES_JSONL.exists():
        raise FileNotFoundError(
            f"Pages file not found: {PAGES_JSONL}"
        )

    CHUNKS_JSONL.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    total_pages = 0
    total_chunks = 0

    with open(
        PAGES_JSONL,
        "r",
        encoding="utf-8"
    ) as input_file, open(
        CHUNKS_JSONL,
        "w",
        encoding="utf-8"
    ) as output_file:

        for line_number, line in enumerate(input_file, 1):

            if not line.strip():
                continue

            try:
                page_data = json.loads(line)

                text = page_data["text"]
                source = page_data["source"]
                page = page_data["page"]
                language = page_data["language"]

            except (json.JSONDecodeError, KeyError) as error:
                raise ValueError(
                    f"Invalid page record at line "
                    f"{line_number}: {error}"
                ) from error

            cleaned_text = clean_text(text)

            if not cleaned_text:
                continue

            chunks = chunk_text(
                text=cleaned_text,
                source=source,
                page=page,
                language=language
            )

            for chunk in chunks:

                output_file.write(
                    json.dumps(
                        chunk,
                        ensure_ascii=False
                    ) + "\n"
                )

            total_pages += 1
            total_chunks += len(chunks)

    print("\nDocument processing completed.")

    print("Pages processed:", total_pages)

    print("Total chunks generated:", total_chunks)

    print("Output:", CHUNKS_JSONL)


if __name__ == "__main__":
    process_documents()
