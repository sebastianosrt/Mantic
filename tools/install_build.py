"""Install an already built, locally staged engine without stopping a service."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from mantic_config import ROOT


def main():
    names = subprocess.check_output(['podman', 'ps', '--format', '{{.Names}}'], text=True).splitlines()
    if set(names) & {'mantic', 'mantic-ds41', 'mantic-validation'}:
        raise RuntimeError('Stop the idle Mantic service or validation run before installing a build')
    source, destination = ROOT / 'build-dev', ROOT / 'build'
    # (installed name: built file) - the image encoder helper is a project of its own (src/vision, tools/build.sh)
    files = {'mantic-engine': 'mantic-engine', 'libmantic_igpu.so': 'libmantic_igpu.so',
             'mantic-vision': 'vision/mantic-vision',
             'mantic-nemochonk': 'src/nemochonk/mantic-nemochonk',
             'libmantic_nemo_hip.so': 'src/nemochonk/libmantic_nemo_hip.so'}
    if not all((source / built).is_file() for built in files.values()):
        raise RuntimeError('Build the engine, the HIP library and the image encoder first (tools/build.sh)')
    destination.mkdir(exist_ok=True)
    hashes = {}
    for name, built in files.items():
        with (source / built).open('rb') as stream:
            hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        temporary = destination / (name + '.new')
        shutil.copy2(source / built, temporary)
        temporary.replace(destination / name)
    (destination / 'BUILD.json').write_text(json.dumps({
        'version': (ROOT / 'VERSION').read_text().strip(), 'qualified': False, 'files': hashes}, indent=2) + '\n')
    print(json.dumps(hashes, indent=2))


if __name__ == '__main__':
    main()
