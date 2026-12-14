"""Small real GGUF fixtures exercise overlay ordering without GPUs or model weights."""
from pathlib import Path
import struct
import tempfile
import unittest

from tools import ds41_overlay as overlay


def string(value):
    raw = value.encode()
    return struct.pack('<Q', len(raw)) + raw


def write_gguf(path, tensors=()):
    header = (struct.pack('<IIQQ', 0x46554747, 3, len(tensors), 2) +
              string('general.architecture') + struct.pack('<I', 8) + string('deepseek41') +
              string('deepseek41.block_count') + struct.pack('<II', 4, 2))
    data = bytearray()
    for name, value, *kind in tensors:
        type_id = kind[0] if kind else 13
        data.extend(b'\0' * (-len(data) % 32))
        header += string(name) + struct.pack('<IQIQ', 1, 256, type_id, len(data))
        data.extend(bytes([value]) * {12: 144, 13: 176, 14: 210, 16: 66}[type_id])  # One block (Q5_K by default).
    path.write_bytes(header + b'\0' * (-len(header) % 32) + data)


class AttentionOverlay(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = self.root / 'base'
        self.pack = self.base / 'pack'
        self.pack.mkdir(parents=True)
        self.names = [f'base-{i:05d}-of-00003.gguf' for i in range(1, 4)]
        self.tensors = [f'blk.{i}.attn_output_b.weight' for i in range(2)]
        write_gguf(self.base / self.names[0])
        write_gguf(self.base / self.names[1], [(self.tensors[0], 1)])
        write_gguf(self.base / self.names[2], [(self.tensors[1], 2)])
        self.patch = self.root / 'patch.gguf'
        write_gguf(self.patch, [(self.tensors[0], 9), (self.tensors[1], 8)])
        (self.pack / 'native_experts.txt').write_text(
            f'# native: absolute offsets in {self.names[0]}, or named shards\n' +
            f'0 29 29 0 7741440 123 456 789 {self.names[1]}\n' +
            f'1 29 29 0 7741440 987 654 321 {self.names[2]} {self.names[1]} {self.names[2]}\n')
        (self.pack / 'index.txt').write_text('\n'.join(
            f'{name} 0 0 0 0 0 0 256 1 8 0 32 0 0 0 0 0 0 0' for name in self.tensors))
        (self.pack / 'dense.bin').write_bytes(b'original dense data')
        (self.pack / 'engram.txt').write_text('shared original Engram')
        self.out = self.root / 'overlay'

    def test_patch_wins_and_original_files_offsets_and_shared_assets_stay_intact(self):
        before = {p: p.read_bytes() for p in self.base.rglob('*') if p.is_file()}
        result = overlay.build_overlay(self.pack, self.patch, self.out)
        found = {}
        for _, path in overlay.read_manifest(self.out / 'pack'):
            reader = overlay.GGUFFile(path)
            with path.open('rb') as stream:
                for tensor in reader.tensors:
                    stream.seek(reader.data_start + tensor.offset)
                    found.setdefault(tensor.name, stream.read(tensor.expected_bytes()))
        self.assertEqual(found, {self.tensors[0]: bytes([9]) * 176, self.tensors[1]: bytes([8]) * 176})
        native = (self.out / 'pack/native_experts.txt').read_text()
        self.assertIn('absolute offsets in overlay-00001-of-00004.gguf', native)
        self.assertIn('123 456 789 overlay-00003-of-00004.gguf', native)
        self.assertIn('987 654 321 overlay-00004-of-00004.gguf overlay-00003-of-00004.gguf', native)
        self.assertEqual((self.out / 'pack/dense.bin').read_bytes(), (self.pack / 'dense.bin').read_bytes())
        self.assertFalse(any(p.is_symlink() for p in self.out.rglob('*')))
        self.assertEqual((self.out / 'pack/engram.txt').read_bytes(), (self.pack / 'engram.txt').read_bytes())
        self.assertEqual({p: p.read_bytes() for p in before}, before)
        self.assertFalse(result['original_weights_modified'])
        for path, sha256 in result['sha256'].items():
            self.assertEqual(overlay.hash_file(Path(path)), sha256)

    def test_unexpected_or_incomplete_patch_is_rejected_without_output(self):
        for tensors in [[(self.tensors[0], 9)], [(self.tensors[0], 9), ('blk.1.ffn_down.weight', 8)]]:
            with self.subTest(tensors=tensors):
                write_gguf(self.patch, tensors)
                with self.assertRaisesRegex(ValueError, 'exactly one attention-output'):
                    overlay.build_overlay(self.pack, self.patch, self.out)
                self.assertFalse(self.out.exists())

    def test_truncated_patch_is_rejected(self):
        self.patch.write_bytes(self.patch.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'Truncated'):
            overlay.build_overlay(self.pack, self.patch, self.out)
        self.assertFalse(self.out.exists())

    def test_dense_pool_attention_cannot_silently_ignore_patch(self):
        index = self.pack / 'index.txt'
        index.write_text(index.read_text().replace('1 8 0', '1 4 0'))
        with self.assertRaisesRegex(ValueError, 'native quantized'):
            overlay.build_overlay(self.pack, self.patch, self.out)

    def test_existing_overlay_is_never_overwritten(self):
        self.out.mkdir()
        marker = self.out / 'keep'
        marker.write_text('retained')
        with self.assertRaisesRegex(ValueError, 'already exists'):
            overlay.build_overlay(self.pack, self.patch, self.out)
        self.assertEqual(marker.read_text(), 'retained')


if __name__ == '__main__':
    unittest.main()
