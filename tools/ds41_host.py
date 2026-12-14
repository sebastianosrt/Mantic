#!/usr/bin/env python3
"""Apply or restore DS4.1 host compaction settings, with a root-owned rollback record."""
import argparse
import fcntl
import json
import os
from pathlib import Path

KNOB = Path('/proc/sys/vm/compaction_proactiveness')
UNEVICTABLE = Path('/proc/sys/vm/compact_unevictable_allowed')
CONFIG = Path('/etc/sysctl.d/90-abyss-ds41.conf')
STATE = Path('/var/lib/abyss-ds41/host-settings.json')
CONTENT = '# DS4.1: avoid proactive compaction invalidating the mixed HIP registered RAM tier.\nvm.compaction_proactiveness = 0\n'


def apply(knob=KNOB, config=CONFIG, state=STATE, unevictable=UNEVICTABLE):
    previous = knob.read_text().strip()
    if not previous.isdecimal() or not 0 <= int(previous) <= 100:
        raise RuntimeError('Unexpected compaction value; nothing changed')
    if state.exists():
        record = json.loads(state.read_text())
        if (knob.read_text().strip() == '0' and config.exists() and config.read_text() == record['config_applied']
                and ('unevictable_previous' not in record or unevictable.read_text().strip() == '0')):
            return
        raise RuntimeError('Existing rollback record differs from active settings; restore it first')
    original = config.read_text() if config.exists() else None
    record = {'previous': previous, 'config_before': original, 'config_applied': CONTENT}
    state.write_text(json.dumps(record, indent=2) + '\n')
    os.chmod(state, 0o600)
    try:
        config.write_text(CONTENT)
        knob.write_text('0\n')
        if knob.read_text().strip() != '0':
            raise RuntimeError('Host rejected compaction setting')
    except BaseException:
        if original is None:
            config.unlink(missing_ok=True)
        else:
            config.write_text(original)
        if knob.read_text().strip() != previous:
            knob.write_text(previous + '\n')
        state.unlink()
        raise


def protect(knob=KNOB, config=CONFIG, state=STATE, unevictable=UNEVICTABLE):
    """Extend an applied profile to prevent compaction moving unevictable pages."""
    record = json.loads(state.read_text())
    before_config = config.read_text()
    if knob.read_text().strip() != '0' or before_config != record['config_applied']:
        raise RuntimeError('Host settings changed after apply; refusing to overwrite those changes')
    if 'unevictable_previous' in record:
        if unevictable.read_text().strip() != '0':
            raise RuntimeError('Unevictable setting changed after protection')
        return
    previous = unevictable.read_text().strip()
    if previous not in ('0', '1'):
        raise RuntimeError('Unexpected unevictable-compaction value')
    before_state = state.read_text()
    record['unevictable_previous'] = previous
    record['config_applied'] = before_config + 'vm.compact_unevictable_allowed = 0\n'
    state.write_text(json.dumps(record, indent=2) + '\n')
    try:
        config.write_text(record['config_applied'])
        unevictable.write_text('0\n')
        if unevictable.read_text().strip() != '0':
            raise RuntimeError('Host rejected unevictable setting')
    except BaseException:
        config.write_text(before_config)
        if unevictable.read_text().strip() != previous:
            unevictable.write_text(previous + '\n')
        state.write_text(before_state)
        raise


def restore(knob=KNOB, config=CONFIG, state=STATE, unevictable=UNEVICTABLE):
    record = json.loads(state.read_text())
    if knob.read_text().strip() != '0' or not config.exists() or config.read_text() != record['config_applied']:
        raise RuntimeError('Host settings changed after apply; refusing to overwrite those changes')
    if 'unevictable_previous' in record:
        if unevictable.read_text().strip() != '0':
            raise RuntimeError('Unevictable setting changed after protection')
        unevictable.write_text(record['unevictable_previous'] + '\n')
    knob.write_text(record['previous'] + '\n')
    if record['config_before'] is None:
        config.unlink()
    else:
        config.write_text(record['config_before'])
    state.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['apply', 'protect', 'restore', 'status'])
    args = parser.parse_args()
    if args.action != 'status':
        if os.geteuid() != 0:
            raise SystemExit('Run with sudo; this changes host compaction settings and retains their previous values.')
        STATE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        gpu_path = Path('/tmp/abyss-ds41-gpu.lock')
        if not gpu_path.exists():
            gpu_path.touch()
        with gpu_path.open('r') as gpu_lock, (STATE.parent / 'host-settings.lock').open('a') as lock:
            try:
                fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit('GPU maintenance is active; no host setting was changed. Retry after it finishes.')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            {'apply': apply, 'protect': protect, 'restore': restore}[args.action]()
    print('vm.compaction_proactiveness=' + KNOB.read_text().strip())
    print('vm.compact_unevictable_allowed=' + UNEVICTABLE.read_text().strip())
    if args.action in ('apply', 'protect'):
        print('Persistent setting installed; rollback: sudo python3 tools/ds41_host.py restore')


if __name__ == '__main__':
    main()
