
import re


def validate_citations(answer, documents):
    """
    Validate citation IDs against retrieved documents.

    Args:
        answer (str): LLM-generated answer containing citations.
        documents (list): Retrieved document passages.

    Returns:
        dict: Cleaned answer and citation validation results.
    """

    # Step 1: Generate valid source IDs
    valid_ids = {
        f"S{index}"
        for index in range(1, len(documents) + 1)
    }

    # Step 2: Extract cited source IDs from the answer
    cited_ids = set(
        re.findall(r"\[S(\d+)\]", answer)
    )

    cited_ids = {
        f"S{citation}"
        for citation in cited_ids
    }

    # Step 3: Identify valid and invalid citations
    valid_citations = cited_ids & valid_ids

    invalid_citations = cited_ids - valid_ids

    # Step 4: Remove invalid citation references
    cleaned_answer = re.sub(
        r"\s*\[S(\d+)\]",
        lambda match: (
            match.group(0)
            if f"S{match.group(1)}" in valid_ids
            else ""
        ),
        answer
    )

    # Step 5: Return validation results
    return {
        "answer": cleaned_answer.strip(),

        "valid_citations": sorted(
            valid_citations
        ),

        "invalid_citations": sorted(
            invalid_citations
        ),

        "has_citation": bool(
            valid_citations
        )
    }


# --------------------------------------------------
# Standalone Testing
# --------------------------------------------------

if __name__ == "__main__":

    # Sample LLM-generated answer
    answer = (
        "AI is a field of computer science [S1]. "
        "It is widely used [S8]."
    )

    # Sample retrieved documents
    documents = [
        {
            "source": "ai.pdf",
            "page": 1
        }
    ]

    # Validate citations
    result = validate_citations(
        answer,
        documents
    )

    # Display results
    print("\n========== CITATION VALIDATION ==========")

    print("\nOriginal Answer:")
    print(answer)

    print("\nValidation Result:")
    print(result)

    print("\nCleaned Answer:")
    print(result["answer"])

    print("\nValid Citations:")
    print(result["valid_citations"])

    print("\nInvalid Citations:")
    print(result["invalid_citations"])

    print("\nHas Valid Citation:")
    print(result["has_citation"])

    print("\n==========================================")
