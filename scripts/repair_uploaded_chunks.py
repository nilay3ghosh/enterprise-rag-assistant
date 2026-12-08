
import json
import re
from pathlib import Path
from collections import defaultdict

from src.pdf_upload_indexer import (
    CHUNKS_PATH,
    get_existing_collection
)


def main():

    print("Checking existing document chunks...")

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(CHUNKS_PATH)

    records = []

    with open(
        CHUNKS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:
            if line.strip():
                records.append(json.loads(line))

    counters = defaultdict(int)
    chunk_mapping = {}

    repaired = 0

    for record in records:

        metadata = record.get("metadata") or {}

        chunk_index = (
            record.get("chunk_index")
            if record.get("chunk_index") is not None
            else metadata.get("chunk_index")
        )

        if chunk_index is None:

            chunk_id = str(
                record.get("chunk_id", "")
            )

            match = re.search(
                r"_c(\d+)$",
                chunk_id
            )

            if match:
                chunk_index = int(match.group(1))

            else:
                key = (
                    record.get("source", ""),
                    record.get("page", 0)
                )

                counters[key] += 1
                chunk_index = counters[key]

            repaired += 1

        record["chunk_index"] = int(chunk_index)

        metadata["chunk_index"] = int(chunk_index)

        record["metadata"] = metadata

        chunk_id = record.get("chunk_id")

        if chunk_id:
            chunk_mapping[str(chunk_id)] = int(chunk_index)

    # Back up original file before modification.
    backup_path = Path(
        str(CHUNKS_PATH) + ".bak"
    )

    if not backup_path.exists():
        backup_path.write_bytes(
            CHUNKS_PATH.read_bytes()
        )

    temporary_path = Path(
        str(CHUNKS_PATH) + ".tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    temporary_path.replace(CHUNKS_PATH)

    print(f"JSONL records repaired: {repaired}")

    # Repair existing ChromaDB metadata too.
    collection = get_existing_collection()

    updated = 0

    ids = list(chunk_mapping.keys())

    for start in range(0, len(ids), 100):

        batch_ids = ids[start:start + 100]

        existing = collection.get(
            ids=batch_ids,
            include=["metadatas"]
        )

        update_ids = []
        update_metadatas = []

        for doc_id, metadata in zip(
            existing["ids"],
            existing["metadatas"]
        ):

            updated_metadata = dict(metadata or {})

            updated_metadata["chunk_index"] = (
                chunk_mapping[doc_id]
            )

            update_ids.append(doc_id)
            update_metadatas.append(updated_metadata)

        if update_ids:

            collection.update(
                ids=update_ids,
                metadatas=update_metadatas
            )

            updated += len(update_ids)

    print(f"ChromaDB records updated: {updated}")

    print("\nRepair completed successfully.")


if __name__ == "__main__":
    main()
