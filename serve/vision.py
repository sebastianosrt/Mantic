"""Pictures for DeepSeek V4.1: from a request's image part to the rows the engine reads in its place.

A picture is read by the checkpoint's own vision encoder - the projector file, `mmproj_file` in mantic.yaml - in a
helper process, build/mantic-vision (src/vision/mantic_vision.cpp: llama.cpp's mtmd library, on the CPU).  It answers
with the picture's block, [start] ([cell] x columns [newline]) x rows [end]: at most 1,024 rows of 5,120 floats,
which the engine puts at the block's positions in the prompt (src/program/image_rows.hpp).

Every position of a block gets a NEGATIVE id made from the picture's SHA-256 and the row's index (image_ids).  The
engine compares prompts by their ids to reuse what it kept of a conversation (its sessions, checkpoints and parked
conversations), so the same picture sent again - every later turn of a chat sends it again - reuses the state read
with it, and another picture of the same size reuses nothing past its first row.  Nothing in the engine has to know
what a picture is for that; it only takes a negative id's row from the files the request names (GEN key img=).

Accepted: base64 `data:` URLs of JPEG and PNG pictures (OpenAI image_url, Anthropic base64 sources).  A remote URL or
a file path is refused: the server fetches and opens nothing on a client's word.
"""

from __future__ import annotations

import base64
import binascii
import collections
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import weakref

# Pictures a request: a sanity bound only (src/program/image_rows.hpp ImageRows::kMaxFiles).  An agent's conversation
# sends every earlier screenshot again with each turn, so what limits it is the context: a block is 184 to 1,024 rows.
MAX_IMAGES = 8192
MAX_IMAGE_BYTES = 16 << 20         # one picture's file
MAX_PIXELS = 64 << 20              # one picture's pixels, decoded (the helper holds them as RGB)
# Pinned rows can temporarily exceed these cache limits while requests are queued.
CACHE_PICTURES = 256
CACHE_BYTES = 5 * 1024**3
ENCODE_THREADS = 16                # the helper's CPU threads
START_S, ENCODE_S = 120.0, 600.0   # the helper's start, one picture

# DeepSeek V4.1's block (inference/image_processor.py; llama.cpp mtmd-image.cpp deepseek41v plan_grid)
PATCH, MERGE, MAX_ROWS, MIN_PIXELS = 14, 3, 1024, 295936


class ImageError(ValueError):
    """A picture that cannot be read: the request is answered 400."""


class EncoderError(RuntimeError):
    """The encoder itself cannot work - its projector file is gone, the helper does not start or stops: the service's
    fault, not the request's, so the request is answered 503 (serve/server.py)."""


def picture_bytes(source: str) -> bytes:
    """A picture part's source (serve/frontend.py _image_source) -> the picture's file bytes."""
    if not isinstance(source, str) or not source.startswith("data:"):
        raise ImageError("images are accepted as base64 data: URLs only (a remote URL or a file path is not "
                         "fetched)")
    head, sep, body = source.partition(",")
    if not sep or not head.endswith(";base64"):
        raise ImageError("an image data: URL must be base64")
    if len(body) > MAX_IMAGE_BYTES * 4 // 3 + 8:
        raise ImageError(f"an image is larger than {MAX_IMAGE_BYTES >> 20} MiB")
    try:
        data = base64.b64decode("".join(body.split()), validate=True)
    except (binascii.Error, ValueError):
        raise ImageError("an image's base64 data does not decode") from None
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageError(f"an image is larger than {MAX_IMAGE_BYTES >> 20} MiB")
    picture_size(data)                       # (a JPEG or a PNG, and not too large: refused here, not by the helper)
    return data


def picture_size(data: bytes) -> tuple[int, int]:
    """(width, height) from a PNG's or a JPEG's header; ImageError for anything else."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24 and data[12:16] == b"IHDR":
        w, h = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    elif data[:2] == b"\xff\xd8":
        w = h = 0
        i = 2
        while i + 4 <= len(data):
            if data[i] != 0xFF:
                break
            marker = data[i + 1]
            if marker == 0xFF:               # (fill bytes)
                i += 1
                continue
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                i += 2
                continue
            length = int.from_bytes(data[i + 2:i + 4], "big")
            # a start of frame: SOF0-SOF15 but DHT (C4), JPG (C8) and DAC (CC)
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                if i + 9 <= len(data):
                    h, w = int.from_bytes(data[i + 5:i + 7], "big"), int.from_bytes(data[i + 7:i + 9], "big")
                break
            if length < 2:
                break
            i += 2 + length
    else:
        raise ImageError("an image must be a JPEG or a PNG")
    if w <= 0 or h <= 0:
        raise ImageError("an image's size cannot be read")
    if w * h > MAX_PIXELS:
        raise ImageError(f"an image is larger than {MAX_PIXELS >> 20} megapixels")
    return w, h


def block_rows(width: int, height: int) -> int:
    """The rows of a picture's block (its positions in the prompt): the encoder's own sizing, so a count needs no
    encoding.  A picture under 544 x 544 pixels is scaled up, a larger one down to fit 1,024 rows, to whole
    14-pixel patches; the aligner merges 3 x 3 patches into a cell; each row of cells ends with a newline."""
    def rows(bh, bw):
        return ((bh // PATCH + MERGE - 1) // MERGE) * ((bw // PATCH + MERGE - 1) // MERGE + 1) + 2

    def align(x):
        return (x + PATCH - 1) // PATCH * PATCH

    if 0 < width * height < MIN_PIXELS:
        ratio = math.sqrt(MIN_PIXELS / (width * height))
        width, height = int(width * ratio), int(height * ratio)
    bw, bh = align(width), align(height)
    if rows(bh, bw) > MAX_ROWS:
        ratio = height / width
        max_w = math.sqrt((MAX_ROWS - 2) / ratio + 0.25) - 0.5
        max_h = max_w * ratio
        cell = PATCH * MERGE
        if max_w < 1.0:
            bh, bw = (MAX_ROWS - 2) // 2 * cell, cell
        elif max_h < 1.0:
            bh, bw = cell, (MAX_ROWS - 3) * cell
        else:
            beta = min(math.floor(max_w) * cell / width, math.floor(max_h) * cell / height)
            bh, bw = math.floor(height * beta / PATCH) * PATCH, math.floor(width * beta / PATCH) * PATCH
    return rows(bh, bw)


def image_ids(digest: bytes, rows: int) -> list[int]:
    """A block's ids: row r's is a 31-bit hash of the picture's digest and r, as -2 - h (-1 stays the engine's
    "unused" mark; every id is a valid int32).  Two pictures share a prefix of ids only by a 2^-31 chance a row."""
    out = []
    for r in range(rows):
        h = int.from_bytes(hashlib.sha256(digest + r.to_bytes(4, "little")).digest()[:4], "little")
        out.append(-2 - h % (2 ** 31 - 2))
    return out


class _RowsFile(str):
    """A path whose lifetime covers the request, even before its generator starts."""


class Vision:
    """The helper process and the rows files it wrote, by picture.  Thread-safe: one picture is encoded at a time,
    and a picture already encoded is found without waiting for that."""

    def __init__(self, exe, mmproj, model, directory, *, threads: int = ENCODE_THREADS, log=print):
        self.exe, self.mmproj, self.model = str(exe), str(mmproj), str(model)
        self.dir = Path(directory)
        self.threads, self.log = threads, log
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()                   # the helper: one picture at a time
        self.cache_lock = threading.Lock()             # the cache below (held for a lookup or an update only)
        self.cache: collections.OrderedDict[str, tuple[Path, int]] = collections.OrderedDict()
        self.pins = collections.Counter()
        self.sizes: dict[str, int] = {}
        # (a cache of this process's lifetime: the files are the helper's output for this projector, and the next
        #  start may run another one)
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir(parents=True, exist_ok=True)
        if any(c in str(self.dir) for c in ", \t\n"):
            raise ValueError(f"the image rows directory {self.dir} must not contain a comma or a space "
                             "(the engine reads the file list as one word)")

    def _lease(self, key, path):
        leased = _RowsFile(path)
        self.pins[key] += 1
        weakref.finalize(leased, self._release, key)
        return leased

    def _release(self, key):
        with self.cache_lock:
            self.pins[key] -= 1
            if not self.pins[key]:
                del self.pins[key]
                self._trim()

    def _cached(self, key: str, digest: bytes):
        with self.cache_lock:
            hit = self.cache.get(key)
            if hit is None or not hit[0].is_file():
                return None
            self.cache.move_to_end(key)
            path = self._lease(key, hit[0])
        return path, image_ids(digest, hit[1])

    def encode(self, data: bytes) -> tuple[str, list[int]]:
        """A picture's file bytes -> (its rows file, its block's ids)."""
        digest = hashlib.sha256(data).digest()
        key = digest.hex()
        hit = self._cached(key, digest)
        if hit is not None:
            return hit
        with self.lock:
            hit = self._cached(key, digest)            # (another request may have encoded it meanwhile)
            if hit is not None:
                return hit
            picture, rows_file = self.dir / f"{key}.img", self.dir / f"{key}.rows"
            picture.write_bytes(data)
            try:
                started = time.monotonic()
                answer = self._ask(f"ENC {picture} {rows_file}")
            finally:
                picture.unlink(missing_ok=True)
            fields = answer.split()
            if len(fields) < 2 or fields[0] != "OK" or not fields[1].isdigit():
                rows_file.unlink(missing_ok=True)
                raise ImageError("the vision encoder could not read an image: " +
                                 (answer[4:] if answer.startswith("ERR ") else answer or "no answer"))
            rows = int(fields[1])
            self.log(f"[mantic] image: {rows} rows encoded in {time.monotonic() - started:.1f} s", flush=True)
            with self.cache_lock:
                self.sizes[key] = rows_file.stat().st_size
                self.cache[key] = (rows_file, rows)
                self.cache.move_to_end(key)
                path = self._lease(key, rows_file)
                self._trim()
            return path, image_ids(digest, rows)

    def _trim(self):
        """Evict the least recent unleased files. Called with cache_lock held."""
        size = sum(self.sizes.values())
        for key in list(self.cache):
            if len(self.cache) <= CACHE_PICTURES and size <= CACHE_BYTES:
                break
            if self.pins[key]:
                continue
            old, _ = self.cache.pop(key)
            size -= self.sizes.pop(key)
            old.unlink(missing_ok=True)

    def _ask(self, line: str) -> str:
        """One command line to the helper (started on the first picture) -> its answer line."""
        from serve.engine import readline_within
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
            return readline_within(self.proc, ENCODE_S, "the vision encoder did not answer").strip()
        except (OSError, RuntimeError) as e:
            self._stop()
            raise EncoderError(f"the vision encoder stopped: {e}") from None

    def _start(self):
        self._stop()
        from serve.engine import readline_within
        # (the file was there when the service started - mantic_config.validate_assets - but it can be deleted or
        # moved under a running service; the helper would only say it cannot read it)
        if not os.path.isfile(self.mmproj):
            raise EncoderError(f"the vision encoder cannot start: its projector {self.mmproj} no longer exists "
                               "(mmproj_file in mantic.yaml)")
        cmd = [self.exe, "--mmproj", self.mmproj, "--model", self.model, "--threads", str(self.threads)]
        env = dict(os.environ, TMPDIR=str(self.dir))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, text=True,
                                     bufsize=1, env=env)
        try:
            ready = readline_within(self.proc, START_S, "the vision encoder did not start").strip()
        except (OSError, RuntimeError) as e:   # (TimeoutError is an OSError)
            self._stop()
            raise EncoderError(str(e)) from None
        if not ready.startswith("READY "):
            self._stop()
            raise EncoderError("the vision encoder did not start: " + (ready[4:] if ready.startswith("ERR ") else ready))
        self.log(f"[mantic] image: the vision encoder is running ({ready[6:]})", flush=True)

    def _stop(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            proc.kill()
            proc.wait()
        for pipe in (proc.stdin, proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass

    def close(self):
        with self.lock:
            self._stop()
