#!/usr/bin/env python3
import argparse
import json
import os
import shlex
import subprocess
import time
from typing import Dict, List


def query_gpu() -> List[Dict[str, float]]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.used,utilization.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return []
    rows = []
    for line in out.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "memory_used_mb": float(parts[1]),
                "utilization_gpu_pct": float(parts[2]),
                "power_w": float(parts[3]),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile wall time and GPU usage for an experiment command.")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--sample_interval", default=1.0, type=float)
    parser.add_argument("--label", default="")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command after --, for example: -- deepspeed ...")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise SystemExit("Missing command. Use: profile_command.py --output_json out.json -- deepspeed ...")

    start = time.time()
    proc = subprocess.Popen(command)
    samples = []
    while proc.poll() is None:
        now = time.time()
        samples.append({"elapsed_sec": now - start, "gpus": query_gpu()})
        time.sleep(max(args.sample_interval, 0.1))
    return_code = proc.wait()
    end = time.time()
    samples.append({"elapsed_sec": end - start, "gpus": query_gpu()})

    flat = [gpu for sample in samples for gpu in sample.get("gpus", [])]
    summary = {
        "label": args.label,
        "command": " ".join(shlex.quote(part) for part in command),
        "return_code": return_code,
        "wall_time_sec": end - start,
        "sample_count": len(samples),
        "peak_memory_used_mb": max([x["memory_used_mb"] for x in flat], default=0.0),
        "avg_gpu_util_pct": sum([x["utilization_gpu_pct"] for x in flat]) / max(len(flat), 1),
        "peak_gpu_util_pct": max([x["utilization_gpu_pct"] for x in flat], default=0.0),
        "avg_power_w": sum([x["power_w"] for x in flat]) / max(len(flat), 1),
        "samples": samples,
    }
    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, ensure_ascii=False, indent=2))
    raise SystemExit(return_code)


if __name__ == "__main__":
    main()
