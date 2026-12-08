
import hashlib

from src.config import CHUNK_SIZE, CHUNK_OVERLAP


def find_chunk_boundary(text, start, end):
    """
    Find a natural sentence/paragraph boundary
    near the end of the current chunk.
    """

    if end >= len(text):
        return end

    minimum_boundary = start + int(CHUNK_SIZE * 0.70)

    separators = ["\n\n", "\n", ". ", "। ", " ", ""]

    for separator in separators:

        if not separator:
            continue

        position = text.rfind(
            separator,
            minimum_boundary,
            end
        )

        if position != -1:
            return position + len(separator)

    return end


def generate_chunk_id(source, page, chunk_index, text):
    """
    Generate a deterministic unique chunk ID.
    """

    raw = f"{source}|{page}|{chunk_index}|{text}"

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


def chunk_text(
    text,
    source,
    page,
    language
):
    """
    Split cleaned text into overlapping chunks.

    Returns a list of dictionaries containing
    text and document metadata.
    """

    if not text or not text.strip():
        return []

    if CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError(
            "CHUNK_OVERLAP must be smaller than CHUNK_SIZE."
        )

    chunks = []

    start = 0
    chunk_index = 0

    while start < len(text):

        end = min(
            start + CHUNK_SIZE,
            len(text)
        )

        if end < len(text):
            end = find_chunk_boundary(
                text,
                start,
                end
            )

        chunk = text[start:end].strip()

        if chunk:

            chunk_id = generate_chunk_id(
                source,
                page,
                chunk_index,
                chunk
            )

            chunks.append({

                "chunk_id": chunk_id,

                "text": chunk,

                "source": source,

                "page": page,

                "language": language,

                "chunk_index": chunk_index

            })

            chunk_index += 1

        if end >= len(text):
            break

        # Move forward while retaining overlap
        next_start = end - CHUNK_OVERLAP

        # Guarantee forward progress
        start = max(
            start + 1,
            next_start
        )

    return chunks


if __name__ == "__main__":

    sample_text = (
        "Artificial Intelligence is transforming "
        "the world. " * 150
    )

    result = chunk_text(
        text=sample_text,
        source="sample.pdf",
        page=1,
        language="english"
    )

    print("Total chunks:", len(result))

    for chunk in result:

        print("\nChunk ID:", chunk["chunk_id"][:12])

        print("Page:", chunk["page"])

        print("Language:", chunk["language"])

        print("Characters:", len(chunk["text"]))
