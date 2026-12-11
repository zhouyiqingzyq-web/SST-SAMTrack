"""Compare the local inherited CSSTrack tree with a pinned read-only source copy."""
import argparse
import csv
import hashlib
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source_paths = {}
    for tree in ("lib", "tracking", "experiments/csstrack"):
        for path in (args.source / tree).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".yaml", ".json"} and path.name != "local.py":
                source_paths[path.relative_to(args.source)] = path
    rows = []
    for relative, original in sorted(source_paths.items()):
        inherited = root / relative
        old_hash = digest(original)
        new_hash = digest(inherited) if inherited.is_file() else ""
        status = "L0 exact" if new_hash == old_hash else "L1 modified" if new_hash else "MISSING"
        rows.append(("CSSTrack", args.commit, str(relative), str(relative), status, old_hash, new_hash))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(("source", "commit", "original_path", "new_path", "classification",
                         "source_sha256", "new_sha256"))
        writer.writerows(rows)
    from collections import Counter
    print(dict(Counter(row[4] for row in rows)), f"written={args.out}")
    if any(row[4] == "MISSING" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
