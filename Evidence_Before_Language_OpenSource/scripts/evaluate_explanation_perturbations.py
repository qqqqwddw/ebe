#!/usr/bin/env python3
"""Evaluate explanation faithfulness under evidence perturbations."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(paths: Iterable[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def top_cues(cue_scores: dict[str, Any], limit: int = 3) -> list[str]:
    pairs: list[tuple[str, float]] = []
    for key, value in (cue_scores or {}).items():
        try:
            pairs.append((str(key), float(value)))
        except Exception:
            continue
    return [key for key, _ in sorted(pairs, key=lambda item: item[1], reverse=True)[:limit]]


def safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def cue_overlap(left: list[str], right: list[str]) -> int:
    return len(set(left[:3]) & set(right[:3]))


def extract_section(text: str, section: str) -> str:
    aliases = {
        "Visual Inconsistencies": r"Visual\s*Inconsistenc(?:y|ies)",
        "Tampered Content": r"Tampered\s*Content",
    }
    name = aliases.get(section, re.escape(section))
    all_names = r"Type|Areas|Tampered\s*Content|Visual\s*Inconsistenc(?:y|ies)|Summary|Consistency"
    match = re.search(
        rf"{name}\s*:\s*(.*?)(?=\n?\s*(?:{all_names})\s*:|$)",
        text or "",
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", match.group(1))).strip()


def sample_key(row: dict[str, Any]) -> str:
    evidence = row.get("evidence", {}) or {}
    return "|".join(
        [
            str(row.get("dataset", "")),
            str(row.get("split", "")),
            str(evidence.get("image_path") or row.get("image_path") or ""),
            str(row.get("gt_class_id", "")),
            str(row.get("pred_class_id", "")),
        ]
    )


def row_features(row: dict[str, Any]) -> dict[str, Any]:
    evidence = row.get("evidence", {}) or {}
    explanation = str(row.get("explanation", "") or "")
    cue_keys = [str(x) for x in row.get("cue_keys", [])]
    expected_cues = top_cues(evidence.get("cue_scores", {}) or {})
    position = str(evidence.get("mask_position", "") or "")
    phrase = str(evidence.get("region_phrase", "") or "")
    region_caption = str(evidence.get("region_caption", "") or "")
    region_subject = str(evidence.get("region_subject", "") or "")
    return {
        "variant": str(row.get("explanation_perturbation", "predicted") or "predicted"),
        "position": position,
        "phrase": phrase,
        "region_caption": region_caption,
        "region_subject": region_subject,
        "type_text": extract_section(explanation, "Type"),
        "areas_text": extract_section(explanation, "Areas"),
        "content_text": extract_section(explanation, "Tampered Content"),
        "visual_text": extract_section(explanation, "Visual Inconsistencies"),
        "summary_text": extract_section(explanation, "Summary"),
        "cue_keys": cue_keys[:3],
        "expected_cues": expected_cues[:3],
        "visual_cue_text": str(evidence.get("visual_cue_text", "") or ""),
        "mask_area_ratio": float(evidence.get("mask_area_ratio", 0.0) or 0.0),
        "position_text_match": bool(position and position in explanation),
        "phrase_text_match": bool(phrase and phrase in explanation),
        "caption_text_match": bool(region_caption and region_caption in explanation),
        "cue_top3_overlap": cue_overlap(cue_keys, expected_cues),
        "cue_top3_full_match": cue_overlap(cue_keys, expected_cues) == 3 if expected_cues else False,
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_sample: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        features = row_features(row)
        by_sample[sample_key(row)][features["variant"]] = features

    variant_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for variants in by_sample.values():
        predicted = variants.get("predicted")
        for variant, features in variants.items():
            item = dict(features)
            if predicted:
                item.update(
                    {
                        "same_position_as_predicted": features["position"] == predicted["position"],
                        "same_phrase_as_predicted": features["phrase"] == predicted["phrase"],
                        "same_subject_as_predicted": features["region_subject"] == predicted["region_subject"],
                        "same_type_text_as_predicted": features["type_text"] == predicted["type_text"],
                        "same_areas_text_as_predicted": features["areas_text"] == predicted["areas_text"],
                        "same_content_text_as_predicted": features["content_text"] == predicted["content_text"],
                        "same_visual_text_as_predicted": features["visual_text"] == predicted["visual_text"],
                        "same_visual_cue_text_as_predicted": (
                            features["visual_cue_text"] == predicted["visual_cue_text"]
                        ),
                        "same_summary_text_as_predicted": features["summary_text"] == predicted["summary_text"],
                        "cue_overlap_with_predicted": cue_overlap(features["cue_keys"], predicted["cue_keys"]),
                        "evidence_cue_overlap_with_predicted": cue_overlap(
                            features["expected_cues"], predicted["expected_cues"]
                        ),
                        "mask_area_delta_from_predicted": abs(
                            float(features["mask_area_ratio"]) - float(predicted["mask_area_ratio"])
                        ),
                    }
                )
            else:
                item.update(
                    {
                        "same_position_as_predicted": False,
                        "same_phrase_as_predicted": False,
                        "same_subject_as_predicted": False,
                        "same_type_text_as_predicted": False,
                        "same_areas_text_as_predicted": False,
                        "same_content_text_as_predicted": False,
                        "same_visual_text_as_predicted": False,
                        "same_visual_cue_text_as_predicted": False,
                        "same_summary_text_as_predicted": False,
                        "cue_overlap_with_predicted": 0,
                        "evidence_cue_overlap_with_predicted": 0,
                        "mask_area_delta_from_predicted": 0.0,
                    }
                )
            variant_rows[variant].append(item)

    summary_rows: list[dict[str, Any]] = []
    for variant, items in sorted(variant_rows.items()):
        n = len(items)
        summary_rows.append(
            {
                "variant": variant,
                "n": n,
                "position_text_match": mean([float(x["position_text_match"]) for x in items]),
                "phrase_text_match": mean([float(x["phrase_text_match"]) for x in items]),
                "caption_text_match": mean([float(x["caption_text_match"]) for x in items]),
                "cue_top3_overlap": mean([float(x["cue_top3_overlap"]) for x in items]),
                "cue_top3_full_match": mean([float(x["cue_top3_full_match"]) for x in items]),
                "same_position_as_predicted": mean([float(x["same_position_as_predicted"]) for x in items]),
                "same_phrase_as_predicted": mean([float(x["same_phrase_as_predicted"]) for x in items]),
                "same_subject_as_predicted": mean([float(x["same_subject_as_predicted"]) for x in items]),
                "same_type_text_as_predicted": mean([float(x["same_type_text_as_predicted"]) for x in items]),
                "same_areas_text_as_predicted": mean([float(x["same_areas_text_as_predicted"]) for x in items]),
                "same_content_text_as_predicted": mean([float(x["same_content_text_as_predicted"]) for x in items]),
                "same_visual_text_as_predicted": mean([float(x["same_visual_text_as_predicted"]) for x in items]),
                "same_visual_cue_text_as_predicted": mean(
                    [float(x["same_visual_cue_text_as_predicted"]) for x in items]
                ),
                "same_summary_text_as_predicted": mean([float(x["same_summary_text_as_predicted"]) for x in items]),
                "cue_overlap_with_predicted": mean([float(x["cue_overlap_with_predicted"]) for x in items]),
                "evidence_cue_overlap_with_predicted": mean(
                    [float(x["evidence_cue_overlap_with_predicted"]) for x in items]
                ),
                "mask_area_delta_from_predicted": mean([float(x["mask_area_delta_from_predicted"]) for x in items]),
                "mean_mask_area_ratio": mean([float(x["mask_area_ratio"]) for x in items]),
            }
        )
    return {"sample_count": len(by_sample), "rows": summary_rows}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", nargs="+")
    parser.add_argument("--output_json", default="")
    parser.add_argument("--output_csv", default="")
    args = parser.parse_args()

    rows = read_jsonl(args.jsonl)
    summary = summarize(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.output_csv:
        write_csv(Path(args.output_csv), summary["rows"])


if __name__ == "__main__":
    main()
