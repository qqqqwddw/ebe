#!/usr/bin/env python3
"""Post-hoc faithfulness sanity check for lightweight explanations.

The original explanation should agree with its own evidence more than with
randomly permuted evidence from other samples.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(paths: Iterable[str]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def top_cues(cue_scores: dict[str, Any], limit: int = 3) -> list[str]:
    pairs = []
    for key, value in cue_scores.items():
        try:
            pairs.append((str(key), float(value)))
        except Exception:
            continue
    return [key for key, _ in sorted(pairs, key=lambda item: item[1], reverse=True)[:limit]]


def row_features(row: dict[str, Any]) -> dict[str, Any]:
    evidence = row.get("evidence", {}) or {}
    explanation = str(row.get("explanation", ""))
    expected_cues = top_cues(evidence.get("cue_scores", {}) or {})
    cue_keys = [str(x) for x in row.get("cue_keys", [])]
    position = str(evidence.get("mask_position", "") or "")
    phrase = str(evidence.get("region_phrase", "") or "")
    return {
        "class_name": str(row.get("class_name") or row.get("pred_class") or "unknown"),
        "explanation": explanation,
        "cue_keys": cue_keys[:3],
        "expected_cues": expected_cues[:3],
        "position": position,
        "phrase": phrase,
    }


def cue_overlap(cue_keys: list[str], expected_cues: list[str]) -> int:
    return len(set(cue_keys[:3]) & set(expected_cues[:3]))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(rows: list[dict[str, Any]], iterations: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    features = [row_features(row) for row in rows]
    features = [f for f in features if f["expected_cues"] and f["cue_keys"]]
    if not features:
        return {"n": 0}

    original_cue = [cue_overlap(f["cue_keys"], f["expected_cues"]) for f in features]
    original_position = [bool(f["position"] and f["position"] in f["explanation"]) for f in features]
    original_phrase = [bool(f["phrase"] and f["phrase"] in f["explanation"]) for f in features]

    random_cue_scores = []
    random_position_scores = []
    random_phrase_scores = []
    for _ in range(max(1, iterations)):
        permuted = features[:]
        rng.shuffle(permuted)
        random_cue_scores.extend(
            cue_overlap(current["cue_keys"], other["expected_cues"])
            for current, other in zip(features, permuted)
        )
        random_position_scores.extend(
            bool(other["position"] and other["position"] in current["explanation"])
            for current, other in zip(features, permuted)
        )
        random_phrase_scores.extend(
            bool(other["phrase"] and other["phrase"] in current["explanation"])
            for current, other in zip(features, permuted)
        )

    return {
        "n": len(features),
        "original_cue_top3_overlap": mean([float(x) for x in original_cue]),
        "random_cue_top3_overlap": mean([float(x) for x in random_cue_scores]),
        "cue_overlap_gain": mean([float(x) for x in original_cue]) - mean([float(x) for x in random_cue_scores]),
        "original_position_match": mean([float(x) for x in original_position]),
        "random_position_match": mean([float(x) for x in random_position_scores]),
        "position_match_gain": mean([float(x) for x in original_position]) - mean([float(x) for x in random_position_scores]),
        "original_phrase_match": mean([float(x) for x in original_phrase]),
        "random_phrase_match": mean([float(x) for x in random_phrase_scores]),
        "phrase_match_gain": mean([float(x) for x in original_phrase]) - mean([float(x) for x in random_phrase_scores]),
    }


def write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", nargs="+")
    parser.add_argument("--positive_class_names", default="forged,tampered")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260530)
    parser.add_argument("--output_json", default="")
    parser.add_argument("--output_csv", default="")
    args = parser.parse_args()

    positives = {item.strip().lower() for item in args.positive_class_names.split(",") if item.strip()}
    rows = read_jsonl(args.jsonl)
    positive_rows = [
        row for row in rows
        if str(row.get("class_name") or row.get("pred_class") or "").lower() in positives
    ]
    summary = {
        "total": len(rows),
        "positive_total": len(positive_rows),
        "positive_class_names": sorted(positives),
        "overall": summarize(positive_rows, iterations=args.iterations, seed=args.seed),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.output_csv:
        write_csv(args.output_csv, [summary["overall"]])


if __name__ == "__main__":
    main()
