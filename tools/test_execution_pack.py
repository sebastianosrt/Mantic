import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import numpy as np

from tools import execution_pack as ep
from tools.shard_manifest import write_manifest, read_manifest, write_source_hashes


class TileCodec(unittest.TestCase):
    def test_all_bits_round_trip_and_size(self):
        rng = np.random.default_rng(82731)
        for ty, size in ep.SIZES.items():
            for rows, cols in [(64, 256), (128, 512), (64, 2304)]:
                with self.subTest(ty=ty, rows=rows, cols=cols):
                    raw = rng.integers(0, 256, rows*cols//256*size, dtype=np.uint8).tobytes()
                    encoded = ep.matrix_pack(raw, ty, rows, cols)
                    self.assertEqual(len(encoded), len(raw))
                    self.assertEqual(ep.matrix_pack(encoded, ty, rows, cols, True), raw)

    def test_reject_geometry_and_length(self):
        for ty, rows, cols in [(2, 64, 256), (16, 63, 256), (16, 64, 255), (16, 64, 256)]:
            with self.assertRaises(ValueError): ep.matrix_pack(b'', ty, rows, cols)


class Pack(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.pack = self.root / 'pack'; self.pack.mkdir()
        self.length = ep.E*ep.F//256*56
        self.data = bytes(range(256))*(self.length//256)
        self.source = self.root / 'source.bin'; self.source.write_bytes(self.data*3)
        write_manifest(self.pack, [('source.bin', self.source)])
        write_source_hashes(self.pack)
        lines = []
        for layer in range(40):
            lines.append(f'{layer} 29 29 {layer*384*self.length*3} {self.length*3} 0 {self.length} {self.length*2} source.bin')
        (self.pack / 'native_experts.txt').write_text('\n'.join(lines)+'\n')

    def make(self, layout='native'):
        output = self.root / (layout+'.mep')
        ep.build(self.pack, output, layout, limit_gib=.008)
        return output

    def test_native_and_tile_records_and_source_comparison(self):
        for layout in ['native', 'tile64']:
            result = ep.verify(self.pack, self.make(layout))
            self.assertEqual(result['experts'], 1)
            self.assertTrue(result['verified'])

    def test_damage_is_rejected(self):
        path = self.make()
        with path.open('r+b') as f:
            f.seek(4096); f.write(b'\xff')
        with self.assertRaisesRegex(ValueError, 'checksum'): ep.verify(self.pack, path)

    def test_source_identity_and_truncation(self):
        path = self.make()
        provenance = self.pack/'sources.sha256'
        original = provenance.read_text()
        provenance.write_text('00'*32 + original[64:])
        with self.assertRaisesRegex(ValueError, 'identity'): ep.verify(self.pack, path)
        provenance.write_text(original)
        with path.open('r+b') as f: f.truncate(path.stat().st_size-4096)
        with self.assertRaisesRegex(ValueError, 'checksum'): ep.verify(self.pack, path)

    def test_no_overwrite(self):
        path = self.make()
        with self.assertRaisesRegex(ValueError, 'already exists'): ep.build(self.pack, path)

    def test_changed_source_cannot_be_relabelled_with_old_identity(self):
        with self.source.open('r+b') as f: f.write(b'\xff')
        with self.assertRaisesRegex(ValueError, 'Source content changed'): self.make()

    def test_native_reader_and_manifest(self):
        if not shutil.which('c++'): self.skipTest('C++ compiler unavailable')
        path = self.make()
        ep.verify(self.pack, path)  # Exercise the cached startup verification and its invalidation below.
        root = Path(__file__).resolve().parents[1]
        codebook = hashlib.sha256((root/'third_party/llama.cpp/ggml/src/ggml-common.h').read_bytes()).hexdigest()
        exe = self.root/'reader'
        subprocess.run(['c++', '-std=c++20', '-I'+str(root/'src'), str(root/'tests/execution_pack_test.cpp'),
                        str(root/'src/core/shard_io.cpp'),
                        '-lcrypto', '-o', str(exe)], check=True, capture_output=True)
        subprocess.run([str(exe), str(path), str(self.pack), codebook], check=True, capture_output=True)
        rng = np.random.default_rng(713)
        for ty, size in ep.SIZES.items():
            raw = rng.integers(0, 256, 128*512//256*size, dtype=np.uint8).tobytes()
            source = self.root/'tile-input'; source.write_bytes(raw)
            output = self.root/'tile-output'
            subprocess.run([str(exe), '--tile', str(source), str(output), str(ty), '128', '512'], check=True)
            self.assertEqual(output.read_bytes(), ep.matrix_pack(raw, ty, 128, 512))
        # Native loader must reject corrupt bytes too, independently of Python verification.
        with path.open('r+b') as stream:
            stream.seek(4096); stream.write(b'\xff')
        self.assertNotEqual(subprocess.run([str(exe), str(path), str(self.pack), codebook],
                                          capture_output=True).returncode, 0)

    def test_manifest_rejects_aliases_and_links(self):
        target = self.root/'alias'; target.symlink_to(self.source)
        with self.assertRaisesRegex(ValueError, 'regular'): write_manifest(self.pack, [('alias', target)])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            write_manifest(self.pack, [('a', self.source), ('a', self.source)])


if __name__ == '__main__': unittest.main()
