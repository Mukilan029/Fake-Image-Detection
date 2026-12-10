from io import BytesIO
import unittest

from PIL import Image, ImageChops

from app import difference_map, read_upload


class ComparisonTests(unittest.TestCase):
    def test_flat_black_has_no_difference(self):
        image = Image.new("RGB", (32, 32), "black")
        self.assertIsNone(difference_map(image).getbbox())

    def test_png_baseline_is_not_recompressed_before_comparison(self):
        image = Image.new("RGB", (32, 32))
        image.putpixel((13, 13), (249, 3, 38))
        upload = BytesIO()
        image.save(upload, "PNG")
        original = read_upload(upload)
        self.assertEqual(original.getpixel((13, 13)), (249, 3, 38))
        jpeg = BytesIO()
        image.save(jpeg, "JPEG", quality=90)
        expected = ImageChops.difference(image, Image.open(jpeg))
        actual = difference_map(original)
        self.assertEqual(actual.getbbox(), expected.getbbox())
        self.assertEqual(max(high for _, high in actual.getextrema()), 255)

    def test_greyscale_is_converted_for_rgb_comparison(self):
        upload = BytesIO()
        Image.new("L", (8, 8), 64).save(upload, "JPEG")
        self.assertEqual(read_upload(upload).mode, "RGB")

    def test_invalid_upload_is_rejected(self):
        with self.assertRaises(OSError):
            read_upload(BytesIO(b"not a photo"))


if __name__ == "__main__":
    unittest.main()
