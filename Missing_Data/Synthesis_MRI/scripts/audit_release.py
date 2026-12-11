"""Fail closed: only enumerated source/documentation files can enter a release."""
from pathlib import Path
import re

RELEASE_FILES = {
    ".gitignore", ".gitattributes", ".github/workflows/tests.yml", "LICENSE", "NOTICE.md",
    "README.md", "pyproject.toml", "configs/train.json", "docs/training.md",
    "docs/validation.md", "scripts/audit_release.py", "scripts/make_release.py",
    "src/breast_mri/__init__.py", "src/breast_mri/config.py", "src/breast_mri/networks.py",
    "src/breast_mri/images.py", "src/breast_mri/checkpoints.py", "src/breast_mri/infer.py",
    "src/breast_mri/training_data.py", "src/breast_mri/losses.py", "src/breast_mri/train.py",
    "tests/conftest.py", "tests/test_contract.py", "tests/test_training.py", "tests/test_release.py",
}
LOCAL_ONLY = {".git", ".pytest_cache", "__pycache__", ".venv", "venv", "build", "dist"}


def audit(root: Path) -> list[Path]:
    root = Path(root).resolve()
    found = set()
    issues = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(part in LOCAL_ONLY or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.is_symlink():
            issues.append(f"Symlink: {relative}")
            continue
        if not path.is_file():
            continue
        name = relative.as_posix()
        found.add(name)
        if name not in RELEASE_FILES:
            issues.append(f"Not on source-only allowlist: {name}")
            continue
        data = path.read_bytes()
        if len(data) > 200_000:
            issues.append(f"Unexpectedly large source file: {name}")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            issues.append(f"Binary file: {name}")
            continue
        patterns = [r"/ocean/projects/[A-Za-z0-9_-]+/", r"/(?:Users|home)/[^/\s]+/",
                    r"bridges[0-9]+\.psc\.edu", r"BEGIN [A-Z ]*PRIVATE KEY", r"AKIA[A-Z0-9]{16}"]
        if any(re.search(pattern, text) for pattern in patterns):
            issues.append(f"Private path, host or credential marker: {name}")
    missing = RELEASE_FILES - found
    issues.extend(f"Missing release file: {name}" for name in sorted(missing))
    if issues:
        raise ValueError("Release audit failed:\n" + "\n".join(issues))
    return [root / name for name in sorted(RELEASE_FILES)]

if __name__ == "__main__":
    files = audit(Path(__file__).resolve().parents[1])
    print(f"PASS: {len(files)} source/documentation files; no bundled data or weights.")
