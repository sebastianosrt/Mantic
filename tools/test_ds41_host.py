import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from tools import ds41_host as host


class HostSettings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paths = [self.root / name for name in ('knob', 'config', 'state')]
        self.knob, self.config, self.state = self.paths
        self.knob.write_text('20\n')

    def test_apply_is_idempotent_and_restore_preserves_previous_setting(self):
        self.config.write_text('# previous local setting\n')
        host.apply(*self.paths)
        host.apply(*self.paths)
        self.assertEqual(self.knob.read_text().strip(), '0')
        self.assertEqual(json.loads(self.state.read_text())['previous'], '20')
        host.restore(*self.paths)
        self.assertEqual(self.knob.read_text().strip(), '20')
        self.assertEqual(self.config.read_text(), '# previous local setting\n')
        self.assertFalse(self.state.exists())

    def test_restore_removes_new_configuration(self):
        host.apply(*self.paths)
        host.restore(*self.paths)
        self.assertFalse(self.config.exists())

    def test_foreign_changes_are_preserved(self):
        host.apply(*self.paths)
        self.knob.write_text('50\n')
        with self.assertRaisesRegex(RuntimeError, 'changed after apply'):
            host.restore(*self.paths)
        with self.assertRaisesRegex(RuntimeError, 'Existing rollback'):
            host.apply(*self.paths)
        self.assertEqual(self.knob.read_text().strip(), '50')

    def test_invalid_value_is_rejected_before_writes(self):
        self.knob.write_text('bad\n')
        with self.assertRaisesRegex(RuntimeError, 'Unexpected'):
            host.apply(*self.paths)
        self.assertFalse(self.state.exists())
        self.assertFalse(self.config.exists())

    def test_failed_sysctl_write_restores_configuration_and_removes_record(self):
        self.config.write_text('# existing\n')
        write = Path.write_text
        def reject_knob(path, content, *args, **kwargs):
            if path == self.knob:
                raise PermissionError('test read-only sysctl')
            return write(path, content, *args, **kwargs)
        with mock.patch.object(Path, 'write_text', reject_knob):
            with self.assertRaises(PermissionError):
                host.apply(*self.paths)
        self.assertEqual(self.knob.read_text().strip(), '20')
        self.assertEqual(self.config.read_text(), '# existing\n')
        self.assertFalse(self.state.exists())

    def test_protection_upgrades_old_record_and_restores_both_settings(self):
        extra = self.root / 'unevictable'
        extra.write_text('1\n')
        host.apply(*self.paths)
        host.protect(*self.paths, extra)
        host.protect(*self.paths, extra)
        host.apply(*self.paths, extra)
        self.assertEqual(extra.read_text().strip(), '0')
        self.assertIn('vm.compact_unevictable_allowed = 0', self.config.read_text())
        host.restore(*self.paths, extra)
        self.assertEqual(extra.read_text().strip(), '1')
        self.assertEqual(self.knob.read_text().strip(), '20')
        self.assertFalse(self.config.exists())

    def test_protection_preserves_a_subsequent_operator_change(self):
        extra = self.root / 'unevictable'
        extra.write_text('1\n')
        host.apply(*self.paths)
        host.protect(*self.paths, extra)
        extra.write_text('1\n')
        with self.assertRaisesRegex(RuntimeError, 'changed after protection'):
            host.restore(*self.paths, extra)
        self.assertEqual(self.knob.read_text().strip(), '0')


if __name__ == '__main__':
    unittest.main()
