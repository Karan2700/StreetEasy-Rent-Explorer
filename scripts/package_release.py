#!/usr/bin/env python3
"""Package the project with its execution status and analysis artifacts."""
import argparse
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def package(root=ROOT, *, allow_pending=False):
    complete = (root/"artifacts/release_verification.json").exists()
    if complete:
        status = json.loads((root/"artifacts/release_verification.json").read_text())
        complete = status.get("status") == "complete"
    if not complete and not allow_pending:
        raise RuntimeError("Full-source training and release verification are incomplete. Use --allow-pending only for a clearly labeled implementation checkpoint.")
    name = "StreetEasy_Rent_Explorer_Project.zip" if complete else "StreetEasy_Implementation_Pending_Data.zip"
    output = root.parent/name
    excluded = {"__pycache__", ".mplconfig", ".venv", ".ipynb_checkpoints", ".git", "dist"}
    paths = [p for p in root.rglob("*") if p.is_file() and not (set(p.relative_to(root).parts)&excluded) and p.name not in {".DS_Store", "LINKEDIN.md", "PROJECT_PLAN.md", "BUILD_STATUS.md", "publication_checkpoint.json", "deployment_verification.json"}]
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=8) as archive:
        for path in sorted(paths):
            archive.write(path,Path("streeteasy-rent-explorer")/path.relative_to(root))
    print(json.dumps({"archive":str(output),"files":len(paths),"bytes":output.stat().st_size,"status":"complete" if complete else "pending_full_source_data"},indent=2))
    return output


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-pending",action="store_true")
    args=parser.parse_args()
    package(allow_pending=args.allow_pending)
