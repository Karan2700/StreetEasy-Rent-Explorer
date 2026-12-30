#!/usr/bin/env python3
"""Check actual release artifacts and Python/browser prediction parity."""
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def verify(root=ROOT):
    book = json.loads((root/"StreetEasy_Rent_Analysis.ipynb").read_text())
    assert book["nbformat"] == 4 and book["nbformat_minor"] == 5
    for cell in book["cells"]:
        if cell["cell_type"] == "code":
            ast.parse(cell["source"])
    artifacts = root / "artifacts"
    required = ["results.json", "selection.json", "splits.csv", "test_metrics.csv", "parity_cases.json", "model.json"]
    missing = [p for p in required if not (artifacts/p).exists()]
    if missing:
        return {"status": "pending_full_source_data", "notebook_syntax": "passed", "missing_actual_outputs": missing}
    assert book["metadata"]["execution_status"] == "completed", "Notebook must execute, not merely exist."
    cells = [c for c in book["cells"] if c["cell_type"] == "code"]
    assert all(c["execution_count"] is not None for c in cells)
    assert not any(o["output_type"] == "error" for c in cells for o in c["outputs"])
    splits = pd.read_csv(artifacts/"splits.csv")
    assert len(splits) == 5000 and splits.rental_id.nunique() == 5000
    assert splits.groupby("building_id").partition.nunique().max() == 1
    results = json.loads((artifacts/"results.json").read_text())
    assert results["building_overlap"] == 0
    assert results["audit"]["rows"] == 5000
    assert hashlib.sha256((root/'data/raw/streeteasy.csv').read_bytes()).hexdigest() == results['provenance']['sha256']
    selection = json.loads((artifacts/"selection.json").read_text())
    assert selection["test_used_for_selection"] is False
    assert results["winner"] == selection["winner"]
    node = os.environ.get("STREETEASY_NODE") or shutil.which("node")
    if not node:
        raise RuntimeError("Node.js is required for final Python/browser parity verification.")
    script = "const fs=require('fs'),a=require(process.argv[1]),m=JSON.parse(fs.readFileSync(process.argv[2])),cases=JSON.parse(fs.readFileSync(process.argv[3]));let maximum=0;for(const c of cases){maximum=Math.max(maximum,Math.abs(a.predict(m,c.input)-c.expected));}if(maximum>1e-6)throw Error('Python/browser mismatch: '+maximum);console.log(JSON.stringify({cases:cases.length,max_absolute_error:maximum}));"
    process = subprocess.run([node,"-e",script,str(root/"web/inference.js"),str(artifacts/"model.json"),str(artifacts/"parity_cases.json")],capture_output=True,text=True,check=True)
    demo = root/"StreetEasy_Rent_Explorer.html"
    content = demo.read_text()
    assert "__PROJECT_DATA__" not in content and "__INFERENCE_JS__" not in content
    assert '<html lang="en">' in content and 'aria-live="polite"' in content
    embedded=json.loads(re.search(r'<script id="project-data" type="application/json">(.*?)</script>',content,re.S).group(1))
    assert embedded['model']==json.loads((artifacts/'model.json').read_text())
    assert embedded['results']==results
    assert len(embedded['reference'])==results['development_rows']
    assert set(r['rental_id'] for r in embedded['reference'])==set(splits[splits.partition=='development'].rental_id)
    smoke=subprocess.run([node,str(root/'scripts/check_demo.js'),str(demo)],capture_output=True,text=True,check=True)
    report = {"status":"complete","notebook":"executed_without_errors","building_overlap":0,"source_rows":5000,"python_browser_parity":json.loads(process.stdout),"demo_interaction_smoke":json.loads(smoke.stdout)}
    (artifacts/"release_verification.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__ == "__main__":
    report=verify()
    print(json.dumps(report,indent=2))
    if report["status"]!="complete":sys.exit(2)
