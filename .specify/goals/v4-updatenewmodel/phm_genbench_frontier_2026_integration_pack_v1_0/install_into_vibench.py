#!/usr/bin/env python3
"""Install the PHM-GenBench Frontier 2026 payload into a PHM-Vibench checkout."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

REQUIRED = [
    "main.py",
    "src/Pipeline_06_generative.py",
    "src/task_factory",
    "src/model_factory",
    "configs/demo/10_generative",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    package_root = Path(__file__).resolve().parent
    payload = package_root / "payload"
    repo = Path(args.repo).expanduser().resolve()
    if not repo.exists():
        raise FileNotFoundError(f"repo not found: {repo}")
    missing = [item for item in REQUIRED if not (repo / item).exists()]
    if missing:
        raise ValueError(f"not a compatible PHM-Vibench checkout; missing: {missing}")

    entries = []
    conflicts = []
    for src in sorted(p for p in payload.rglob("*") if p.is_file()):
        rel = src.relative_to(payload)
        dst = repo / rel
        src_hash = sha256(src)
        existed = dst.exists()
        same = existed and sha256(dst) == src_hash
        if existed and not same and not args.force:
            conflicts.append(str(rel))
        entries.append({
            "path": str(rel),
            "source_sha256": src_hash,
            "existed": existed,
            "same": same,
            "created": not existed,
            "overwritten": existed and not same and args.force,
        })

    print(f"Repository: {repo}")
    print(f"Payload files: {len(entries)}")
    for item in entries:
        action = "SKIP-SAME" if item["same"] else ("OVERWRITE" if item["overwritten"] else ("CREATE" if item["created"] else "CONFLICT"))
        print(f"[{action}] {item['path']}")

    if conflicts:
        print("\nConflicts detected; rerun with --force only after reviewing:")
        for item in conflicts:
            print(f"- {item}")
        return 2

    if args.dry_run:
        return 0

    for src in sorted(p for p in payload.rglob("*") if p.is_file()):
        rel = src.relative_to(payload)
        dst = repo / rel
        if dst.exists() and sha256(dst) == sha256(src):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    manifest = {
        "package": "phm_genbench_frontier_2026_integration_pack_v1_0",
        "installed_at": datetime.now(timezone.utc).isoformat(),
        "repo": str(repo),
        "entries": entries,
    }
    manifest_path = repo / ".phm_frontier_2026_install_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] install manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
