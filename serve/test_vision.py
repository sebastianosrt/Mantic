"""serve/test_vision.py - pictures for DeepSeek V4.1 (serve/vision.py), without the encoder or a GPU.

    python -m unittest serve.test_vision -v
"""
from __future__ import annotations

import base64
import os
import struct
import sys
import tempfile
import textwrap
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.vision import (EncoderError, ImageError, MAX_IMAGE_BYTES, Vision, block_rows, image_ids, picture_bytes,  # noqa: E402
                          picture_size)


def png(width: int, height: int) -> bytes:
    """A real (if dull) PNG of that size."""
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
    rows = (b"\x00" + bytes(width * 3)) * height
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def jpeg(width: int, height: int) -> bytes:
    """A JPEG's header up to its frame (an APP0 segment first, as cameras write): enough for picture_size."""
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, height, width, 3) + bytes(9)
    return b"\xff\xd8" + app0 + sof + b"\xff\xd9"


def data_url(data: bytes, kind="image/png") -> str:
    return f"data:{kind};base64," + base64.b64encode(data).decode()


class PictureSize(unittest.TestCase):
    def test_png_and_jpeg(self):
        self.assertEqual(picture_size(png(640, 488)), (640, 488))
        self.assertEqual(picture_size(jpeg(1920, 1080)), (1920, 1080))
        # a progressive JPEG (SOF2) behind fill bytes
        progressive = jpeg(800, 600).replace(b"\xff\xc0", b"\xff\xff\xc2")
        self.assertEqual(picture_size(progressive), (800, 600))

    def test_other_files_are_refused(self):
        for data in (b"GIF89a" + bytes(20), b"not an image", b"", b"\xff\xd8\xff\xd9", png(1, 1)[:20]):
            with self.subTest(data=data[:10]), self.assertRaises(ImageError):
                picture_size(data)

    def test_too_many_pixels(self):
        with self.assertRaisesRegex(ImageError, "megapixels"):
            picture_size(jpeg(30000, 30000))


class BlockRows(unittest.TestCase):
    # (width, height) -> the rows build/mantic-vision answered for a picture of that size (2026-11-18, the pinned
    # projector and llama.cpp b11890): the sizing here must be the encoder's, or the token count is wrong
    MEASURED = {(640, 488): 206, (1920, 1080): 968, (100, 100): 184, (544, 544): 184, (545, 545): 184,
                (543, 545): 184, (3000, 200): 367, (200, 3000): 434, (10000, 100): 722, (100, 10000): 958,
                (14, 14): 184, (1, 1): 184, (4000, 3000): 1001, (1024, 768): 496, (800, 600): 317,
                (1280, 853): 674, (2048, 2048): 994, (300, 5000): 938, (1, 2000): 1024, (2000, 1): 583,
                (5000, 4): 461}

    def test_the_encoders_sizes(self):
        for (w, h), rows in self.MEASURED.items():
            with self.subTest(size=(w, h)):
                self.assertEqual(block_rows(w, h), rows)

    def test_never_more_than_the_block_bound(self):
        for w in (1, 7, 99, 543, 1000, 1999, 4096, 12345):
            for h in (1, 13, 300, 1081, 7000):
                self.assertLessEqual(block_rows(w, h), 1024)


class ImageIds(unittest.TestCase):
    def test_ids(self):
        a, b = image_ids(b"\x01" * 32, 300), image_ids(b"\x02" * 32, 300)
        self.assertEqual(a, image_ids(b"\x01" * 32, 300))            # the same picture, the same ids
        self.assertEqual(len(a), 300)
        self.assertTrue(all(-(2 ** 31) <= i <= -2 for i in a + b))    # int32, and never -1
        self.assertNotEqual(a[0], b[0])                               # another picture differs from its first row
        self.assertEqual(len(set(a)), 300)
        self.assertEqual(image_ids(b"\x01" * 32, 10), a[:10])         # (a row's id is its own)


class PictureBytes(unittest.TestCase):
    def test_data_urls(self):
        data = png(20, 10)
        self.assertEqual(picture_bytes(data_url(data)), data)
        wrapped = "data:image/png;base64," + "\n".join(textwrap.wrap(base64.b64encode(data).decode(), 60))
        self.assertEqual(picture_bytes(wrapped), data)
        self.assertEqual(picture_bytes(data_url(jpeg(10, 10), "image/jpeg")), jpeg(10, 10))

    def test_refused(self):
        for source, why in (("https://example.com/cat.png", "data: URLs only"), ("/etc/passwd", "data: URLs only"),
                            ("data:image/png,rawbytes", "base64"), ("data:image/png;base64,@@@@", "does not decode"),
                            (data_url(b"plain text"), "JPEG or a PNG"), (None, "data: URLs only")):
            with self.subTest(source=str(source)[:30]), self.assertRaisesRegex(ImageError, why):
                picture_bytes(source)

    def test_too_large(self):
        big = png(1, 1) + bytes(MAX_IMAGE_BYTES)
        with self.assertRaisesRegex(ImageError, "larger than"):
            picture_bytes(data_url(big))


# A stand-in for build/mantic-vision: the same protocol, rows of the picture's first byte; "die" in the file name
# ends it mid-request, "bad" gets an ERR.
FAKE_HELPER = r'''
import struct, sys
print("READY 4 deepseek41v", flush=True)
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        break
    _, image, out = line.split(" ")
    if "die" in open(image, "rb").read().decode("latin-1"):
        sys.exit(3)
    if "slow" in open(image, "rb").read().decode("latin-1"):
        import time
        time.sleep(2)
    if "bad" in open(image, "rb").read().decode("latin-1"):
        print("ERR the image could not be preprocessed", flush=True)
        continue
    data = open(image, "rb").read()
    rows = 3
    with open(out, "wb") as f:
        f.write(struct.pack("<4i", 0x3152564D, rows, 4, 0) + struct.pack("<12f", *([float(data[0])] * 12)))
    with open(sys.argv[-1], "a") as log:
        log.write("encoded\n")
    print(f"OK {rows} 1", flush=True)
'''


class VisionProcess(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.helper = d / "helper.py"
        self.helper.write_text(FAKE_HELPER)
        self.calls = d / "calls.txt"
        exe = d / "mantic-vision"
        exe.write_text(f"#!/bin/sh\nexec {sys.executable} {self.helper} \"$@\" {self.calls}\n")
        exe.chmod(0o755)
        self.projector = d / "proj.gguf"
        self.projector.write_bytes(b"GGUF")
        self.vision = Vision(exe, self.projector, d / "model.gguf", d / "rows", log=lambda *a, **k: None)

    def tearDown(self):
        self.vision.close()
        self.tmp.cleanup()

    def encodes(self):
        return len(self.calls.read_text().splitlines()) if self.calls.exists() else 0

    def test_encode_and_cache(self):
        path, ids = self.vision.encode(b"A picture")
        self.assertEqual(Path(path).parent, self.vision.dir)
        self.assertEqual(len(ids), 3)
        self.assertEqual(struct.unpack("<4i", Path(path).read_bytes()[:16]), (0x3152564D, 3, 4, 0))
        self.assertEqual(self.vision.encode(b"A picture"), (path, ids))     # the same picture: no second encode
        self.assertEqual(self.encodes(), 1)
        other, other_ids = self.vision.encode(b"B picture")
        self.assertNotEqual(other, path)
        self.assertNotEqual(other_ids[0], ids[0])
        self.assertEqual(self.encodes(), 2)
        self.assertFalse(any(p.suffix == ".img" for p in self.vision.dir.iterdir()))   # (the picture is not kept)

    def test_errors_and_a_restart(self):
        with self.assertRaisesRegex(ImageError, "could not be preprocessed"):
            self.vision.encode(b"a bad picture")
        with self.assertRaisesRegex(ImageError, "could not read an image"):
            self.vision.encode(b"it will die here")
        path, ids = self.vision.encode(b"C picture")                        # a new helper takes the next one
        self.assertTrue(Path(path).is_file())

    def test_a_projector_deleted_under_the_service(self):
        # the file was there at the start; gone, the encoder says so (not "not a vision projector") and the request
        # is the service's fault (EncoderError: 503), not the client's (ImageError: 400)
        self.projector.unlink()
        with self.assertRaisesRegex(EncoderError, "proj.gguf no longer exists") as caught:
            self.vision.encode(b"A picture")
        self.assertNotIsInstance(caught.exception, ValueError)
        self.assertEqual(self.encodes(), 0)
        self.assertFalse(any(p.suffix == ".img" for p in self.vision.dir.iterdir()))
        self.projector.write_bytes(b"GGUF")                                 # put back: the next picture works
        path, _ = self.vision.encode(b"A picture")
        self.assertTrue(Path(path).is_file())

    def test_a_helper_that_does_not_start(self):
        self.helper.write_text('print("ERR the projector is not a vision projector", flush=True)\n')
        with self.assertRaisesRegex(EncoderError, "did not start: the projector is not a vision projector"):
            self.vision.encode(b"A picture")
        self.assertIsNone(self.vision.proc)

    def test_the_cache_is_bounded(self):
        from unittest import mock
        from serve import vision as V
        with mock.patch.object(V, "CACHE_PICTURES", 2):
            first = str(self.vision.encode(b"1")[0])  # do not retain the lease
            self.vision.encode(b"2")
            self.vision.encode(b"3")
            self.assertFalse(Path(first).exists())
            self.assertEqual(len(list(self.vision.dir.glob("*.rows"))), 2)

    def test_byte_budget_only_evicts_unleased_files(self):
        from unittest import mock
        from serve import vision as V
        with mock.patch.object(V, "CACHE_BYTES", 0):
            path, _ = self.vision.encode(b"A picture")
            plain = str(path)
            self.vision.encode(b"B picture")
            self.assertTrue(Path(plain).exists())
            del path
            self.assertFalse(Path(plain).exists())

    def test_queued_files_are_kept_until_released(self):
        # a request with more pictures than the bound: every one of its files is still there for the engine
        from unittest import mock
        from serve import vision as V
        with mock.patch.object(V, "CACHE_PICTURES", 2):
            files = [self.vision.encode(bytes([65 + k]) + b" picture")[0] for k in range(5)]
            self.assertTrue(all(Path(f).exists() for f in files))
            other, _ = self.vision.encode(b"A picture")
            files.clear()
            self.vision.encode(b"F picture")
            self.assertTrue(Path(other).exists())
            self.assertEqual(len(list(self.vision.dir.glob("*.rows"))), 2)

    def test_a_cached_picture_does_not_wait_for_an_encode(self):
        import threading
        import time
        cached, _ = self.vision.encode(b"A picture")
        slow = threading.Thread(target=self.vision.encode, args=(b"a slow picture",))
        slow.start()
        time.sleep(0.3)                                  # (the slow one holds the helper now)
        t0 = time.monotonic()
        self.assertEqual(self.vision.encode(b"A picture")[0], cached)
        self.assertLess(time.monotonic() - t0, 0.5)
        slow.join()
        self.assertEqual(self.encodes(), 2)

    def test_a_directory_the_engine_cannot_take(self):
        with self.assertRaisesRegex(ValueError, "comma or a space"):
            Vision("x", "y", "z", Path(self.tmp.name) / "a,b")


if __name__ == "__main__":
    unittest.main()
