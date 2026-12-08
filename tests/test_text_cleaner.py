
import unittest

from src.text_cleaner import clean_text


class TestTextCleaner(unittest.TestCase):

    def test_whitespace(self):

        result = clean_text("Hello    World")

        self.assertEqual(result, "Hello World")

    def test_hindi_unicode(self):

        text = "भारत एक देश है।"

        result = clean_text(text)

        self.assertEqual(result, text)

    def test_null_character(self):

        result = clean_text("Hello\x00World")

        self.assertEqual(result, "HelloWorld")

    def test_empty_text(self):

        self.assertEqual(clean_text(""), "")

    def test_invalid_input(self):

        with self.assertRaises(TypeError):
            clean_text(123)


if __name__ == "__main__":
    unittest.main()
