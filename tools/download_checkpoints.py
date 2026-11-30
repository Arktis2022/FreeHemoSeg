"""Download the published R1 tensor-only checkpoints and verify SHA-256."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.request


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--model", choices=["vm", "sam", "both"], default="both")
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "configs" / "checkpoints.json"
    models = json.loads(manifest.read_text())["models"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in (["vm", "sam"] if args.model == "both" else [args.model]):
        item = models[name]
        target = args.output_dir / item["filename"]
        if target.exists():
            if digest(target) != item["sha256"]:
                raise ValueError(f"Existing {target} has a different checksum; choose another output directory")
            print(f"Verified existing {target}")
            continue
        print(f"Downloading {item['filename']}", flush=True)
        fd, temporary_name = tempfile.mkstemp(prefix=item["filename"] + ".", suffix=".part", dir=args.output_dir)
        temporary = Path(temporary_name)
        try:
            checksum = hashlib.sha256()
            request = urllib.request.Request(item["url"], headers={"User-Agent": "FreeHemoSeg-checkpoint-downloader"})
            with os.fdopen(fd, "wb") as output:
                with urllib.request.urlopen(request, timeout=120) as response:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        checksum.update(chunk)
                        output.write(chunk)
            if checksum.hexdigest() != item["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {item['filename']}; download not installed")
            temporary.replace(target)
            print(f"Verified {target}", flush=True)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
