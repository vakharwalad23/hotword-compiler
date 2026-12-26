import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_tracked_files_are_ascii() -> None:
    listed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True, text=True
    )
    names = [name for name in listed.stdout.split("\0") if name]
    assert names
    assert all(name.isascii() for name in names)
    assert [n for n in names if not (ROOT / n).read_bytes().isascii()] == []
