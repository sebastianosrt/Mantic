"""Build and run only the explicit GPU-free native test set."""
import json
import subprocess
from mantic_config import ROOT


def main():
    names = json.loads((ROOT / 'config/host-tests.json').read_text())
    subprocess.run(['cmake', '-S', '.', '-B', 'build-dev'], cwd=ROOT, check=True)
    subprocess.run(['cmake', '--build', 'build-dev', '--target', *names, '-j', '3'], cwd=ROOT, check=True)
    subprocess.run(['ctest', '--test-dir', 'build-dev', '--output-on-failure',
                    '-R', '^(' + '|'.join(names) + ')$'], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
