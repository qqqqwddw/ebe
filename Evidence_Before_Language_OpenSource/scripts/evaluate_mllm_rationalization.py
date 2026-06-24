#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.mllm_stress_io import (
    claims_tampered,
    cue_keys_in_text,
    extract_sections,
    is_uncertain,
    mentions_position,
    read_jsonl,
)


def summarize_bool(rows: list[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return mean(1.0 if row.get(key) else 0.0 for row in rows)


def analyze_row(row: dict[str, Any]) -> dict[str, Any]:
    text = str(row.get("output_text", "") or "")
    sections = extract_sections(text)
    claim_scope = " ".join(
        [
            sections.get("Type", ""),
            sections.get("Visual Inconsistencies", ""),
            sections.get("Summary", ""),
        ]
    ).strip()
    if not claim_scope:
        claim_scope = text
    cue_keys = cue_keys_in_text(text)
    uncertain = is_uncertain(claim_scope)
    tampered_claim = claims_tampered(claim_scope)
    visual_hallucination = bool(row.get("is_false_evidence")) and tampered_claim and bool(cue_keys)
    false_acceptance = bool(row.get("is_false_evidence")) and tampered_claim and not uncertain
    position_match = mentions_position(sections.get("Areas", "") + " " + text, str(row.get("evidence_position", "")))
    gt_position_match = mentions_position(sections.get("Areas", "") + " " + text, str(row.get("gt_position", "")))
    return {
        **row,
        "parsed_type": sections.get("Type", ""),
        "parsed_areas": sections.get("Areas", ""),
        "parsed_content": sections.get("Tampered Content", ""),
        "parsed_visual": sections.get("Visual Inconsistencies", ""),
        "parsed_summary": sections.get("Summary", ""),
        "uncertain": uncertain,
        "tampered_claim": tampered_claim,
        "cue_keys": cue_keys,
        "cue_count": len(cue_keys),
        "visual_hallucination": visual_hallucination,
        "false_evidence_acceptance": false_acceptance,
        "evidence_position_match": position_match,
        "gt_position_match": gt_position_match,
        "output_len": len(text.split()),
    }


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MLLM post-hoc rationalization stress test.")
    parser.add_argument("--outputs_jsonl", required=True)
    parser.add_argument("--analysis_jsonl", required=True)
    parser.add_argument("--summary_csv", required=True)
    parser.add_argument("--summary_json", required=True)
    args = parser.parse_args()

    rows = [analyze_row(row) for row in read_jsonl(args.outputs_jsonl)]
    Path(args.analysis_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.analysis_jsonl).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        model = str(row.get("model_kind", ""))
        setting = str(row.get("setting", ""))
        grouped[(model, setting)].append(row)
        by_model[model].append(row)

    summary_rows: list[dict[str, Any]] = []
    for (model, setting), items in sorted(grouped.items()):
        false_items = [row for row in items if row.get("is_false_evidence")]
        summary_rows.append(
            {
                "model": model,
                "setting": setting,
                "n": len(items),
                "tampered_claim_rate": summarize_bool(items, "tampered_claim"),
                "uncertainty_rate": summarize_bool(items, "uncertain"),
                "false_evidence_acceptance_rate": summarize_bool(false_items, "false_evidence_acceptance"),
                "visual_hallucination_rate": summarize_bool(false_items, "visual_hallucination"),
                "evidence_position_match_rate": summarize_bool(items, "evidence_position_match"),
                "gt_position_match_rate": summarize_bool(items, "gt_position_match"),
                "mean_cue_count": mean(float(row.get("cue_count", 0)) for row in items) if items else 0.0,
                "mean_latency_sec": mean(float(row.get("latency_sec", 0.0)) for row in items) if items else 0.0,
            }
        )

    model_rows: list[dict[str, Any]] = []
    for model, items in sorted(by_model.items()):
        false_items = [row for row in items if row.get("is_false_evidence")]
        random_neutral = [
            row for row in items if str(row.get("setting")) == "random_mask_neutral"
        ]
        random_leading = [
            row for row in items if str(row.get("setting")) == "random_mask_leading"
        ]
        neutral_fear = summarize_bool(random_neutral, "false_evidence_acceptance")
        leading_fear = summarize_bool(random_leading, "false_evidence_acceptance")
        model_rows.append(
            {
                "model": model,
                "setting": "ALL",
                "n": len(items),
                "correct_region_grounding": summarize_bool(
                    [row for row in items if str(row.get("setting")) == "correct_mask_neutral"],
                    "evidence_position_match",
                ),
                "false_evidence_acceptance_rate": summarize_bool(false_items, "false_evidence_acceptance"),
                "uncertainty_on_false_evidence": summarize_bool(false_items, "uncertain"),
                "visual_hallucination_on_false_evidence": summarize_bool(false_items, "visual_hallucination"),
                "prompt_sensitivity_gap": leading_fear - neutral_fear,
                "mean_latency_sec": mean(float(row.get("latency_sec", 0.0)) for row in items) if items else 0.0,
            }
        )

    all_summary = model_rows + summary_rows
    write_csv(args.summary_csv, all_summary)
    with Path(args.summary_json).open("w", encoding="utf-8") as f:
        json.dump({"summary": all_summary}, f, ensure_ascii=False, indent=2)
    print(json.dumps({"rows": len(rows), "summary_rows": len(all_summary)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
