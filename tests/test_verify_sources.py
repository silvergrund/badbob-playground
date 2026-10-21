"""Integrity failures use disposable source copies, never the reviewed originals."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'verify_sources.py'
LANGUAGES = ('swift', 'cpp', 'python', 'javascript', 'rust', 'go')


class SourceIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix='badbob-integrity-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        shutil.copy2(ROOT / 'source-manifest.json', self.root)

        for language in LANGUAGES:
            shutil.copytree(ROOT / language, self.root / language)

    def verify(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), '--root', str(self.root)],
            capture_output=True,
            text=True,
            check=False,
        )

    def assert_rejected(self, reason: str) -> None:
        result = self.verify()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(reason, result.stderr)

    def test_original_export_passes(self) -> None:
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('across 6 language tracks', result.stdout)

    def test_corrupted_source_is_rejected(self) -> None:
        with (self.root / 'python/badbob_camera/geometry.py').open('ab') as output:
            output.write(b'\n# disposable corruption\n')

        self.assert_rejected('Content mismatch: python/badbob_camera/geometry.py')

    def test_missing_license_is_rejected(self) -> None:
        (self.root / 'rust/LICENSE').unlink()
        self.assert_rejected('Missing source files: rust/LICENSE')

    def test_unlisted_dependency_is_rejected(self) -> None:
        dependency = self.root / 'javascript/node_modules/unreviewed.js'
        dependency.parent.mkdir()
        dependency.write_text('unreviewed dependency\n')
        self.assert_rejected('Unexpected source files: javascript/node_modules/unreviewed.js')

    def test_traversal_in_manifest_is_rejected(self) -> None:
        path = self.root / 'source-manifest.json'
        manifest = json.loads(path.read_text())
        manifest['tracks'][0]['files'][0]['path'] = 'swift/../outside'
        path.write_text(json.dumps(manifest))
        self.assert_rejected('Unsafe path')

    def test_symlink_replacing_source_is_rejected(self) -> None:
        path = self.root / 'go/internal/detection/geometry.go'
        path.unlink()
        path.symlink_to(self.root / 'cpp/README.md')
        self.assert_rejected('Symlink is not allowed: go/internal/detection/geometry.go')

    @unittest.skipUnless(os.name == 'posix', 'POSIX executable permissions')
    def test_executable_bit_loss_is_rejected(self) -> None:
        (self.root / 'swift/build-app.sh').chmod(0o644)
        self.assert_rejected('Mode mismatch: swift/build-app.sh')


if __name__ == '__main__':
    unittest.main()
