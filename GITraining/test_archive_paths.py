import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

from data import io_path, read, md5, raw_mapping


class ArchivePathTests(unittest.TestCase):
    def test_short_path_reads_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp)/'state.json'
            payload = b'{"state": "Functional_Dark"}'
            file.write_bytes(payload)
            self.assertEqual(read(file), {'state': 'Functional_Dark'})
            self.assertEqual(md5(file), hashlib.md5(payload).hexdigest())
            self.assertEqual(io_path(file), file)

    @unittest.skipUnless(os.name == 'nt', 'Windows archive path regression')
    def test_long_raw_mapping_and_sidecar(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/('capture_' + 'x' * (206-len(temp)-1-8))
            job = root/('a'*32)
            raw = job/(('b'*32)+'.giraw')
            sidecar = raw.with_suffix('.json')
            self.assertGreater(len(str(raw)), 260)
            io_path(job).mkdir(parents=True)
            try:
                payload = struct.pack('<13I', 0x57415247, 1, 0, 0, 0, 0, 2, 2, 4, 65, 0, 1, 1)
                payload += struct.pack('<16fB', *([1.0]*16), 1)*4
                payload += struct.pack('<i42f', 0, *([0.0]*42))
                io_path(raw).write_bytes(payload)
                io_path(sidecar).write_text(json.dumps({'padded_border': 0}), encoding='utf-8')
                row = {'raw_job': 'a'*32, 'raw_mapping': 'b'*32, 'raw_md5': hashlib.md5(payload).hexdigest()}
                samples, mapped, mask, triangles, elements, meta = raw_mapping(root, row)
                self.assertEqual(samples.shape, (2, 2, 16))
                self.assertTrue(mask.all())
                self.assertEqual(triangles.shape, (1, 3, 14))
                self.assertEqual(meta['padded_border'], 0)
                self.assertEqual(md5(raw), row['raw_md5'])
            finally:
                # Only remove this test's own files and empty directories.
                io_path(raw).unlink(missing_ok=True)
                io_path(sidecar).unlink(missing_ok=True)
                io_path(job).rmdir()
                io_path(root).rmdir()


if __name__ == '__main__':
    unittest.main()
