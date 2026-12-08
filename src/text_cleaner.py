
import re
import unicodedata


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text while preserving
    English and Hindi Unicode characters.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    if not text.strip():
        return ""

    # 1. Unicode normalization
    text = unicodedata.normalize("NFC", text)

    # 2. Remove null characters
    text = text.replace("\x00", "")

    # 3. Remove unwanted control characters
    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Cc"
        or char in "\n\t\r"
    )

    # 4. Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # 5. Remove excessive horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # 6. Remove spaces around newlines
    text = re.sub(r" *\n *", "\n", text)

    # 7. Reduce excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 8. Remove leading/trailing whitespace
    text = text.strip()

    return text


if __name__ == "__main__":

    english = "Hello    World!\n\n\nThis is a test."
    hindi = "भारत    एक देश है।"

    print("English:")
    print(clean_text(english))

    print("\nHindi:")
    print(clean_text(hindi))
