import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from data import read,md5
from platform_runtime import FileLock,remap_paths,resolve_device,cuda_rng_state


class PortabilityTests(unittest.TestCase):
    def test_cpu_does_not_call_cuda(self):
        with patch('torch.cuda.get_rng_state',side_effect=AssertionError('CUDA touched')):
            self.assertIsNone(cuda_rng_state(resolve_device('cpu')))
        with patch('torch.cuda.is_available',return_value=False):
            self.assertEqual(str(resolve_device('auto')),'cpu')
            with self.assertRaises(RuntimeError):resolve_device('cuda')

    def test_path_map_preserves_archive_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);mapping=root/'map.json';archive=root/'archive.json'
            mapping.write_text(json.dumps({'D:/original':str(root/'local'),'D:/original/special':str(root/'special')}))
            archive.write_text(json.dumps({'path':r'd:\original\batch\state.json','nested':['D:/original/special/x'],'no_match':'D:/original2/x','ue':'/Game/Map.Actor'}))
            before=md5(archive)
            with patch.dict(os.environ,{'GI_PATH_MAP':str(mapping)}):
                value=read(archive)
                self.assertEqual(Path(value['path']),root/'local/batch/state.json')
                self.assertEqual(Path(value['nested'][0]),root/'special/x')
                self.assertEqual(value['no_match'],'D:/original2/x');self.assertEqual(value['ue'],'/Game/Map.Actor')
                with self.assertRaises(ValueError):remap_paths('D:/original/../escape')
            self.assertEqual(md5(archive),before)

    def test_lock_excludes_other_process_and_releases(self):
        with tempfile.TemporaryDirectory() as temp:
            lock=FileLock(str(Path(temp)/'worker.lock'),timeout=0)
            code='from filelock import FileLock; import sys; lock=FileLock(sys.argv[1],timeout=0); lock.acquire(); lock.release()'
            def child():return subprocess.run([sys.executable,'-c',code,lock.lock_file],capture_output=True).returncode
            with lock:self.assertNotEqual(child(),0)
            self.assertEqual(child(),0)


if __name__=='__main__':unittest.main()
