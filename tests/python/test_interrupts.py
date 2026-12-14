"""Real signal and process cleanup checks, without loading weights or using GPUs."""
import contextlib
import fcntl
import io
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from cli.main import main
from tools.launch import run_foreground

ROOT = Path(__file__).resolve().parents[2]
SERVER = """
import sys, types
from serve import server
# Only tokenization and hardware telemetry are stubbed; server and engine
# startup, signal handling, the HTTP listener, and shutdown are real.
sys.modules['mantic_tokenizer'] = types.SimpleNamespace(
    Tokenizer=types.SimpleNamespace(from_dir=lambda _: server.ByteTokenizer()))
server.Service.start_telemetry = lambda self: None
raise SystemExit(server.main())
"""
ENGINE = """
import os, signal, sys, time
from pathlib import Path
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
root = Path(os.environ['FAKE_ROOT'])
(root / 'engine.pid').write_text(str(os.getpid()))
if os.environ.get('FAKE_LOADING'):
    time.sleep(60)
print('READY 4096 stop', flush=True)
for line in sys.stdin:
    if line.strip() == 'QUIT':
        (root / 'quitting').touch()
        if os.environ.get('FAKE_IGNORE_QUIT'):
            continue
        # Longer than subprocess.call's short KeyboardInterrupt wait.
        time.sleep(.75)
        (root / 'closed').touch()
        break
"""


class Interrupts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.procs = []
        self.addCleanup(self.clean_processes)
        self.output = bytearray()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            self.port = sock.getsockname()[1]

    def clean_processes(self):
        # Each test owns these processes; never signal a real serving instance.
        for proc in reversed(self.procs):
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
            proc.stdout.close()
        pid_file = self.root / 'engine.pid'
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass

    def start(self, cmd):
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, start_new_session=True)
        self.procs.append(proc)
        return proc

    def wait_for(self, proc, predicate):
        deadline = time.monotonic() + 10
        while not predicate():
            if time.monotonic() >= deadline or proc.poll() is not None:
                self.fail(f'process did not reach expected state: {self.output.decode()}')
            if select.select([proc.stdout], [], [], .05)[0]:
                self.output.extend(os.read(proc.stdout.fileno(), 65536))

    def finish(self, proc, expected):
        output, _ = proc.communicate(timeout=10)
        self.output.extend(output)
        text = self.output.decode()
        self.assertEqual(proc.returncode, expected, text)
        self.assertNotIn('Traceback', text)
        self.assertNotIn('KeyboardInterrupt', text)
        with socket.socket() as sock:
            self.assertNotEqual(sock.connect_ex(('127.0.0.1', self.port)), 0)

    def start_cli(self):
        proc = self.start(['./mantic', 'serve', '--mock', '--port', str(self.port)])
        self.wait_for(proc, lambda: b'ready: http' in self.output)
        return proc

    def start_engine_server(self, *, loading=False, ignore_quit=False):
        exe = self.root / 'engine'
        exe.write_text(f'#!{sys.executable}\n' + ENGINE)
        exe.chmod(0o755)
        (self.root / 'vocab.json').write_text('{}')
        config = self.root / 'config.json'
        config.write_text(json.dumps({
            'exe': str(exe), 'args': [], 'tokenizer': str(self.root),
            'env': {'FAKE_ROOT': str(self.root), 'FAKE_LOADING': '1' if loading else '',
                    'FAKE_IGNORE_QUIT': '1' if ignore_quit else '', 'MANTIC_ENGINE_QUIT_S': '2',
                    'MANTIC_IGPU': '0'},
        }))
        proc = self.start([sys.executable, '-c', SERVER, '--engine', 'mantic',
                           '--config', str(config), '--port', str(self.port)])
        pid_file = self.root / 'engine.pid'
        self.wait_for(proc, lambda: pid_file.exists() and pid_file.read_text().isdigit())
        if not loading:
            self.wait_for(proc, lambda: b'ready: http' in self.output)
        return proc

    def assert_engine_gone(self):
        pid = int((self.root / 'engine.pid').read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_cli_terminal_interrupt(self):
        proc = self.start_cli()
        os.killpg(proc.pid, signal.SIGINT)
        self.finish(proc, 130)

    def test_cli_parent_only_interrupt_is_forwarded(self):
        proc = self.start_cli()
        proc.send_signal(signal.SIGINT)
        self.finish(proc, 130)

    def test_cli_sigterm_is_forwarded(self):
        proc = self.start_cli()
        proc.terminate()
        self.finish(proc, 143)

    def test_foreground_waits_for_cleanup_despite_repeated_interrupts(self):
        child = """
import signal, time
stopping = False
def stop(sig, frame):
    global stopping
    stopping = True
signal.signal(signal.SIGINT, stop)
print('child ready', flush=True)
while not stopping:
    time.sleep(.01)
print('child stopping', flush=True)
time.sleep(.75)
print('child closed', flush=True)
"""
        wrapper = f"""
import sys
from pathlib import Path
from unittest.mock import patch
from tools import launch
launch.ROOT = Path({str(self.root)!r})
launch.GPU_LOCK = launch.ROOT / 'gpu.lock'
with patch.object(launch, 'check', return_value={{'ready': True}}), \\
     patch.object(launch, 'ensure_image'), \\
     patch.object(launch, 'capture', return_value=''), \\
     patch.object(launch, 'write_effective'), \\
     patch.object(launch, 'command', return_value=[sys.executable, '-c', {child!r}]):
    raise SystemExit(launch.launch({{}}))
"""
        proc = self.start([sys.executable, '-c', wrapper])
        self.wait_for(proc, lambda: b'child ready' in self.output)
        os.killpg(proc.pid, signal.SIGINT)
        self.wait_for(proc, lambda: b'child stopping' in self.output)
        os.killpg(proc.pid, signal.SIGINT)
        with (self.root / 'gpu.lock').open() as lock:
            with self.assertRaises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.finish(proc, 130)
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assertIn(b'child closed', self.output)

    def test_loading_interrupt_reaps_engine(self):
        proc = self.start_engine_server(loading=True)
        os.killpg(proc.pid, signal.SIGINT)
        self.finish(proc, 130)
        self.assert_engine_gone()

    def test_loading_sigterm_reaps_engine(self):
        proc = self.start_engine_server(loading=True)
        proc.terminate()
        self.finish(proc, 0)
        self.assert_engine_gone()

    def test_repeated_interrupts_allow_engine_quit_to_finish(self):
        proc = self.start_engine_server()
        os.killpg(proc.pid, signal.SIGINT)
        self.wait_for(proc, lambda: (self.root / 'quitting').exists())
        os.killpg(proc.pid, signal.SIGINT)
        proc.terminate()
        self.finish(proc, 130)
        self.assertTrue((self.root / 'closed').exists())
        self.assert_engine_gone()

    def test_ready_sigterm_allows_engine_quit_to_finish(self):
        proc = self.start_engine_server()
        proc.terminate()
        self.finish(proc, 0)
        self.assertTrue((self.root / 'closed').exists())
        self.assert_engine_gone()

    def test_interrupt_reaps_engine_that_ignores_quit(self):
        proc = self.start_engine_server(ignore_quit=True)
        proc.send_signal(signal.SIGINT)
        self.finish(proc, 130)
        self.assertTrue((self.root / 'quitting').exists())
        self.assertFalse((self.root / 'closed').exists())
        self.assert_engine_gone()

    def test_foreground_preserves_failure_status_and_handlers(self):
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        self.assertEqual(run_foreground([sys.executable, '-c', 'raise SystemExit(7)']), 7)
        with self.assertRaises(FileNotFoundError):
            run_foreground([str(self.root / 'missing')])
        self.assertEqual(previous, {sig: signal.getsignal(sig) for sig in previous})

    def test_preflight_interrupt_is_reported_without_traceback(self):
        with patch('sys.argv', ['mantic', 'serve']), \
             patch('cli.main.load', side_effect=KeyboardInterrupt), \
             contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(main(), 130)
        self.assertEqual(stderr.getvalue().strip(), 'mantic: interrupted')


if __name__ == '__main__':
    unittest.main()
