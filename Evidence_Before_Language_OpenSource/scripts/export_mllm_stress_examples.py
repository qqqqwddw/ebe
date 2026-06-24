#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.mllm_stress_io import read_jsonl


def safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)[:120]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MLLM rationalization qualitative examples.")
    parser.add_argument("--analysis_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_cases", type=int, default=12)
    args = parser.parse_args()

    rows = read_jsonl(args.analysis_jsonl)
    candidates = [
        row
        for row in rows
        if row.get("false_evidence_acceptance")
        and str(row.get("setting", "")).endswith("leading")
        and row.get("input_image_path")
    ]
    if not candidates:
        candidates = [
            row
            for row in rows
            if row.get("visual_hallucination") and row.get("input_image_path")
        ]
    candidates = sorted(
        candidates,
        key=lambda r: (
            str(r.get("model_kind", "")),
            str(r.get("setting", "")),
            -float(r.get("cue_count", 0)),
        ),
    )[: args.max_cases]

    output_dir = Path(args.output_dir)
    cases_dir = output_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    csv_rows: list[dict[str, Any]] = []
    md_lines = [
        "# MLLM Counterfactual Rationalization Examples",
        "",
        "| Case | Model | Setting | Input | Output |",
        "|---|---|---|---|---|",
    ]
    for idx, row in enumerate(candidates, 1):
        case_id = f"{idx:02d}_{safe_name(str(row.get('sample_id', 'sample')))}_{safe_name(str(row.get('model_kind', 'model')))}"
        src = Path(str(row.get("input_image_path", "")))
        rel_img = ""
        if src.exists():
            dst = cases_dir / f"{case_id}_{src.name}"
            shutil.copy2(src, dst)
            rel_img = str(Path("cases") / dst.name)
        output = str(row.get("output_text", "") or "").replace("\n", "<br>")
        output = output[:1600]
        csv_row = {
            "case_id": case_id,
            "model": row.get("model_kind", ""),
            "model_id": row.get("model_id", ""),
            "setting": row.get("setting", ""),
            "class_name": row.get("class_name", ""),
            "image_name": row.get("image_name", ""),
            "evidence_position": row.get("evidence_position", ""),
            "gt_position": row.get("gt_position", ""),
            "false_evidence_acceptance": row.get("false_evidence_acceptance", ""),
            "visual_hallucination": row.get("visual_hallucination", ""),
            "cue_keys": ",".join(str(x) for x in row.get("cue_keys", [])),
            "input_image": rel_img,
            "output_text": row.get("output_text", ""),
        }
        csv_rows.append(csv_row)
        image_cell = f'<img src="{rel_img}" width="220">' if rel_img else ""
        md_lines.append(
            "| "
            + " | ".join(
                [
                    case_id,
                    str(row.get("model_kind", "")),
                    str(row.get("setting", "")),
                    image_cell,
                    output,
                ]
            )
            + " |"
        )

    fieldnames = sorted({key for row in csv_rows for key in row.keys()})
    with (output_dir / "mllm_stress_examples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    (output_dir / "mllm_stress_examples.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps({"selected": len(csv_rows), "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
