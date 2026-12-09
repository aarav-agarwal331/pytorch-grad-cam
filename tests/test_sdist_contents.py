import os
import subprocess
import sys
import tarfile

import pytest

pytest.importorskip("setuptools")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_sdist_contains_files_setup_py_reads(tmp_path):
    # setup.py opens README.md and requirements.txt, so an sdist without
    # them cannot be installed (FileNotFoundError at build time).
    # A fresh egg-info dir is used because a stale SOURCES.txt from an
    # earlier build would add the missing files back and hide the problem.
    egg_base = tmp_path / "egg"
    dist_dir = tmp_path / "dist"
    egg_base.mkdir()
    subprocess.run(
        [sys.executable, "setup.py", "-q",
         "egg_info", "--egg-base", str(egg_base),
         "sdist", "--dist-dir", str(dist_dir)],
        cwd=REPO_ROOT, check=True, capture_output=True)
    (archive,) = dist_dir.glob("*.tar.gz")
    with tarfile.open(archive) as tar:
        names = {name.split("/", 1)[1] for name in tar.getnames() if "/" in name}
    assert "setup.py" in names
    assert "README.md" in names
    assert "requirements.txt" in names
