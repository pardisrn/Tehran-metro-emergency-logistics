"""Verify the original input and output snapshot using only the standard library."""
from hashlib import sha256
from pathlib import Path
import json

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
errors = []
for name, digest in manifest.items():
    path = root / name
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
        errors.append(name)
if errors:
    raise SystemExit("Missing or modified files:\n" + "\n".join(errors))
print(f"Verified {len(manifest)} original files.")
