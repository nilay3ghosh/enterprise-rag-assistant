
from src.generator import Generator


def main():
    print("=" * 60)
    print("       ENTERPRISE RAG - GROQ LLM CONNECTION TEST")
    print("=" * 60)

    try:
        # Initialize the Generator
        generator = Generator()

        print("\n[INFO] Testing Groq API connection...")

        # Sample question and retrieved document
        question = (
            "Explain artificial intelligence in two sentences."
        )

        documents = [
            {
                "source": "sample.pdf",
                "page": 1,
                "language": "english",
                "text": (
                    "Artificial intelligence is a branch "
                    "of computer science focused on building "
                    "systems capable of tasks that normally "
                    "require human intelligence."
                )
            }
        ]

        # Generate answer using the existing Generator interface
        result = generator.generate_answer(
            question=question,
            documents=documents
        )

        # Validate response
        if not isinstance(result, dict):
            raise TypeError(
                "Generator must return a dictionary."
            )

        if "answer" not in result:
            raise KeyError(
                "The response does not contain an 'answer' field."
            )

        # Display results
        print("\n" + "=" * 60)
        print("[SUCCESS] Groq API connection successful!")
        print("=" * 60)

        print("\nQUESTION:")
        print(question)

        print("\nGENERATED ANSWER:")
        print(result["answer"])

        print("\nMODEL:")
        print(result.get("model", "Not provided"))

        print("\nTOKEN USAGE:")
        print(result.get("usage", "Not provided"))

        print("\n" + "=" * 60)
        print("LLM CONNECTION TEST COMPLETED")
        print("=" * 60)

    except Exception as error:
        print("\n" + "=" * 60)
        print("[ERROR] LLM CONNECTION TEST FAILED")
        print("=" * 60)

        print(f"\nError type: {type(error).__name__}")
        print(f"Error details: {error}")

        raise


if __name__ == "__main__":
    main()
