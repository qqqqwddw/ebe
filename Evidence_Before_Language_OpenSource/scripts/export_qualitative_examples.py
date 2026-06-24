#!/usr/bin/env python3
"""Export qualitative explanation cases with visual panels and text."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any


VISUAL_KEYS = [
    "original_path",
    "gt_overlay_path",
    "pred_overlay_path",
    "topk_overlay_path",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def image_name(row: dict[str, Any]) -> str:
    evidence = row.get("evidence") or {}
    return Path(evidence.get("image_path") or row.get("image_path") or "").name


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def safe_name(name: str) -> str:
    stem = Path(name).stem
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in stem)


def choose_cases(rows: list[dict[str, Any]], max_cases: int) -> list[dict[str, Any]]:
    rows = [r for r in rows if int(r.get("gt_class_id", -1)) == 2 and all(r.get(k) for k in VISUAL_KEYS[:3])]
    for row in rows:
        area = to_float(row.get("gt_mask_area_ratio"))
        row["_area_bin"] = "small" if area < 0.05 else "large" if area >= 0.20 else "medium"
        row["_iou"] = to_float(row.get("mask_iou"))
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(candidates: list[dict[str, Any]], limit: int) -> None:
        for row in candidates:
            name = Path(str(row.get("image_path", ""))).name
            if name in seen:
                continue
            selected.append(row)
            seen.add(name)
            if len(selected) >= max_cases or limit <= 1:
                return
            limit -= 1

    add(sorted([r for r in rows if r["_area_bin"] == "small"], key=lambda r: r["_iou"], reverse=True), 3)
    add(sorted([r for r in rows if r["_area_bin"] == "medium"], key=lambda r: r["_iou"], reverse=True), 4)
    add(sorted([r for r in rows if r["_area_bin"] == "large"], key=lambda r: r["_iou"], reverse=True), 3)
    add(sorted(rows, key=lambda r: r["_iou"]), max_cases - len(selected))
    add(sorted(rows, key=lambda r: r["_iou"], reverse=True), max_cases - len(selected))
    return selected[:max_cases]


def copy_visuals(row: dict[str, Any], case_dir: Path) -> dict[str, str]:
    case_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    for key in VISUAL_KEYS:
        src_raw = row.get(key)
        if not src_raw:
            continue
        src = Path(str(src_raw))
        if not src.exists():
            continue
        dst = case_dir / src.name
        shutil.copy2(src, dst)
        copied[key] = dst.name
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis_jsonl", required=True)
    parser.add_argument("--explanation_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_cases", type=int, default=12)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    cases_dir = output_dir / "cases"
    output_dir.mkdir(parents=True, exist_ok=True)

    analysis_rows = read_jsonl(Path(args.analysis_jsonl))
    explanation_rows = [
        row
        for row in read_jsonl(Path(args.explanation_jsonl))
        if str(row.get("explanation_perturbation", "predicted")) == "predicted"
    ]
    exp_by_name = {image_name(row): row for row in explanation_rows}
    selected = choose_cases(analysis_rows, args.max_cases)

    csv_rows: list[dict[str, Any]] = []
    md_lines = [
        "# Qualitative Evidence Examples",
        "",
        "| Image | Original | GT Mask | Pred Mask | Top-k Evidence | Explanation |",
        "|---|---|---|---|---|---|",
    ]
    for index, row in enumerate(selected, 1):
        name = Path(str(row.get("image_path", ""))).name
        case_id = f"{index:02d}_{safe_name(name)}"
        copied = copy_visuals(row, cases_dir / case_id)
        exp = exp_by_name.get(name, {})
        explanation = str(exp.get("explanation", "")).replace("\n", "<br>")
        explanation = explanation[:1200]
        csv_row = {
            "case_id": case_id,
            "image": name,
            "mask_iou": row.get("mask_iou", ""),
            "gt_mask_area_ratio": row.get("gt_mask_area_ratio", ""),
            "pred_mask_area_ratio": row.get("pred_mask_area_ratio", ""),
            "region_subject": (exp.get("evidence") or {}).get("region_subject", ""),
            "cue_keys": ",".join(str(x) for x in exp.get("cue_keys", [])),
            "cue_scores": json.dumps((exp.get("evidence") or {}).get("cue_scores", {}), ensure_ascii=False),
            "visual_cue_text": (exp.get("evidence") or {}).get("visual_cue_text", ""),
            "explanation": exp.get("explanation", ""),
        }
        for key, filename in copied.items():
            csv_row[key] = str(Path("cases") / case_id / filename)
        csv_rows.append(csv_row)

        def img_cell(key: str) -> str:
            rel = csv_row.get(key, "")
            return f'<img src="{rel}" width="160">' if rel else ""

        md_lines.append(
            "| "
            + " | ".join(
                [
                    case_id,
                    img_cell("original_path"),
                    img_cell("gt_overlay_path"),
                    img_cell("pred_overlay_path"),
                    img_cell("topk_overlay_path"),
                    explanation,
                ]
            )
            + " |"
        )

    fieldnames = sorted({key for row in csv_rows for key in row.keys()})
    with (output_dir / "qualitative_examples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    (output_dir / "qualitative_examples.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps({"selected": len(csv_rows), "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
