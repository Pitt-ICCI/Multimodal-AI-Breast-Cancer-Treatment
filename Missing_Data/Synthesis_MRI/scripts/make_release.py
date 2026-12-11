"""Package only audited source files; output must be outside the source tree."""
import argparse
from pathlib import Path
import zipfile
from audit_release import audit

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if root == output or root in output.parents:
        parser.error("Place the ZIP outside the repository")
    files = audit(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED) as archive:
        for source in files:
            archive.write(source, (Path(root.name) / source.relative_to(root)).as_posix())
    print(f"Created {output.name} with {len(files)} audited files.")

if __name__ == "__main__":
    main()
