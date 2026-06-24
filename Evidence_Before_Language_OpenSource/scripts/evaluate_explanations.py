#!/usr/bin/env python3
import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Any, Dict, Iterable, List


def read_jsonl(paths: Iterable[str]) -> List[Dict[str, Any]]:
    rows = []
    for path in paths:
        with open(path, "r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def top_cues(cue_scores: Dict[str, Any], limit: int = 3) -> List[str]:
    pairs = []
    for key, value in cue_scores.items():
        try:
            pairs.append((key, float(value)))
        except Exception:
            continue
    return [key for key, _ in sorted(pairs, key=lambda item: item[1], reverse=True)[:limit]]


def safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def score_row(row: Dict[str, Any]) -> Dict[str, Any]:
    evidence = row.get("evidence", {}) or {}
    explanation = str(row.get("explanation", ""))
    cue_keys = [str(x) for x in row.get("cue_keys", [])]
    expected_cues = top_cues(evidence.get("cue_scores", {}) or {})
    position = str(evidence.get("mask_position", ""))
    region_subject = evidence.get("region_subject")
    region_caption = evidence.get("region_caption")
    region_phrase = str(evidence.get("region_phrase", ""))
    keywords = row.get("keywords", []) or []

    cue_overlap = len(set(cue_keys[:3]) & set(expected_cues[:3]))
    return {
        "position_text_match": bool(position and position in explanation),
        "cue_top3_overlap": cue_overlap,
        "cue_top3_full_match": cue_overlap == 3 if expected_cues else False,
        "has_region_subject": bool(region_subject),
        "has_region_caption": bool(region_caption),
        "has_region_phrase": bool(region_phrase and region_phrase in explanation),
        "keyword_count": len(keywords),
        "keyword_count_ok": 3 <= len(keywords) <= 6,
        "mask_area_ratio": float(evidence.get("mask_area_ratio", 0.0) or 0.0),
        "class_name": row.get("class_name") or row.get("pred_class") or "unknown",
        "split": row.get("split", "unknown"),
    }


def summarize(scored: List[Dict[str, Any]], group_key: str) -> List[Dict[str, Any]]:
    grouped = defaultdict(list)
    for row in scored:
        grouped[str(row.get(group_key, "unknown"))].append(row)
    rows = []
    for group, items in sorted(grouped.items()):
        n = len(items)
        rows.append(
            {
                group_key: group,
                "n": n,
                "position_text_match": safe_div(sum(x["position_text_match"] for x in items), n),
                "cue_top3_overlap": safe_div(sum(x["cue_top3_overlap"] for x in items), n),
                "cue_top3_full_match": safe_div(sum(x["cue_top3_full_match"] for x in items), n),
                "has_region_subject": safe_div(sum(x["has_region_subject"] for x in items), n),
                "has_region_caption": safe_div(sum(x["has_region_caption"] for x in items), n),
                "has_region_phrase": safe_div(sum(x["has_region_phrase"] for x in items), n),
                "keyword_count_ok": safe_div(sum(x["keyword_count_ok"] for x in items), n),
                "mean_mask_area_ratio": safe_div(sum(x["mask_area_ratio"] for x in items), n),
            }
        )
    return rows


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate lightweight explanation faithfulness from JSONL outputs.")
    parser.add_argument("jsonl", nargs="+", help="Explanation JSONL files from test_clip.py/test_brgen_clip.py")
    parser.add_argument("--output_json", default="", help="Path to save summary JSON")
    parser.add_argument("--output_csv", default="", help="Path to save grouped CSV")
    parser.add_argument("--group_by", default="split", choices=["split", "class_name"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.jsonl)
    scored = [score_row(row) for row in rows]
    grouped = summarize(scored, args.group_by)
    overall = summarize(scored, "__all__") if scored else []
    if overall:
        overall[0]["__all__"] = "all"
    summary = {"total": len(rows), "overall": overall[0] if overall else {}, "groups": grouped}

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    if args.output_csv:
        write_csv(args.output_csv, grouped)


if __name__ == "__main__":
    main()
