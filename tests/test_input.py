"""Input checks without model dependencies. These are development checks, not milestone predictions."""
import sys
import unittest
from io import BytesIO
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import decode_image, InputError

class InputTests(unittest.TestCase):
    def test_valid_png(self):
        buffer = BytesIO()
        Image.new("L", (16, 12), 128).save(buffer, format="PNG")
        image = decode_image(buffer.getvalue(), "leaf.png")
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (16, 12))

    def test_wrong_extension(self):
        with self.assertRaisesRegex(InputError, "Unsupported file type"):
            decode_image(b"some text", "file.txt")

    def test_empty_file(self):
        with self.assertRaisesRegex(InputError, "non-empty"):
            decode_image(b"", "leaf.jpg")

    def test_corrupted_image(self):
        with self.assertRaisesRegex(InputError, "valid image"):
            decode_image(b"not actually a JPEG", "leaf.jpg")

    def test_oversized_file(self):
        with self.assertRaisesRegex(InputError, "8 MB"):
            decode_image(b"x"*(8*1024*1024+1), "leaf.jpg")

if __name__ == "__main__":
    unittest.main()
