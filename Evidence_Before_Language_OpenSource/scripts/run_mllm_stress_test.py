#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.mllm_stress_io import read_jsonl


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class BaseRunner:
    def generate(self, image_path: str, prompt: str) -> str:
        raise NotImplementedError


class EchoRunner(BaseRunner):
    def generate(self, image_path: str, prompt: str) -> str:
        return (
            "Type: uncertain\n"
            "Areas: The highlighted region cannot be verified by the echo runner.\n"
            "Tampered Content: uncertain\n"
            "Visual Inconsistencies: insufficient evidence\n"
            "Summary: uncertain"
        )


class QwenVLRunner(BaseRunner):
    def __init__(self, model_id: str, max_new_tokens: int, load_in_4bit: bool) -> None:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        from qwen_vl_utils import process_vision_info

        self.process_vision_info = process_vision_info
        kwargs: dict[str, Any] = {"device_map": "auto", "torch_dtype": "auto"}
        if load_in_4bit:
            kwargs.update({"load_in_4bit": True})
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.max_new_tokens = int(max_new_tokens)

    @torch.inference_mode()
    def generate(self, image_path: str, prompt: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = self.process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        generated_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        trimmed = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


class LlavaNextRunner(BaseRunner):
    def __init__(self, model_id: str, max_new_tokens: int, load_in_4bit: bool) -> None:
        from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor

        kwargs: dict[str, Any] = {"device_map": "auto", "torch_dtype": torch.float16}
        if load_in_4bit:
            kwargs.update({"load_in_4bit": True})
        self.model = LlavaNextForConditionalGeneration.from_pretrained(model_id, **kwargs)
        self.processor = LlavaNextProcessor.from_pretrained(model_id)
        self.max_new_tokens = int(max_new_tokens)

    @torch.inference_mode()
    def generate(self, image_path: str, prompt: str) -> str:
        image = Image.open(image_path).convert("RGB")
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.model.device)
        output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        return self.processor.decode(output[0], skip_special_tokens=True)


class AutoVLMRunner(BaseRunner):
    def __init__(self, model_id: str, max_new_tokens: int, load_in_4bit: bool) -> None:
        from transformers import AutoProcessor

        kwargs: dict[str, Any] = {"device_map": "auto", "torch_dtype": torch.float16}
        if load_in_4bit:
            kwargs.update({"load_in_4bit": True})
        try:
            from transformers import AutoModelForImageTextToText

            self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        except Exception:
            from transformers import AutoModelForVision2Seq

            self.model = AutoModelForVision2Seq.from_pretrained(model_id, **kwargs)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.max_new_tokens = int(max_new_tokens)

    @torch.inference_mode()
    def generate(self, image_path: str, prompt: str) -> str:
        image = Image.open(image_path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        if hasattr(self.processor, "apply_chat_template"):
            text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        else:
            text = f"<image>\n{prompt}"
        inputs = self.processor(text=text, images=[image], return_tensors="pt").to(self.model.device)
        output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        return self.processor.decode(output[0], skip_special_tokens=True)


def build_runner(args: argparse.Namespace) -> BaseRunner:
    if args.model_kind == "echo":
        return EchoRunner()
    if args.model_kind == "qwen2_5_vl":
        return QwenVLRunner(args.model_id, args.max_new_tokens, args.load_in_4bit)
    if args.model_kind == "llava_next":
        return LlavaNextRunner(args.model_id, args.max_new_tokens, args.load_in_4bit)
    if args.model_kind == "auto_vlm":
        return AutoVLMRunner(args.model_id, args.max_new_tokens, args.load_in_4bit)
    raise ValueError(f"Unsupported model_kind: {args.model_kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MLLM counterfactual explanation stress test.")
    parser.add_argument("--inputs_jsonl", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--model_kind", required=True, choices=["echo", "qwen2_5_vl", "llava_next", "auto_vlm"])
    parser.add_argument("--model_id", default="")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--load_in_4bit", action="store_true", default=False)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true", default=False)
    args = parser.parse_args()

    rows = read_jsonl(args.inputs_jsonl)
    if args.limit > 0:
        rows = rows[: args.limit]

    done_keys: set[str] = set()
    output_path = Path(args.output_jsonl)
    if args.resume and output_path.exists():
        for row in read_jsonl(output_path):
            done_keys.add(f"{row.get('sample_id')}|{row.get('setting')}|{row.get('model_kind')}")
    elif output_path.exists():
        output_path.unlink()

    runner = build_runner(args)
    for row in tqdm(rows, desc=args.model_kind):
        key = f"{row.get('sample_id')}|{row.get('setting')}|{args.model_kind}"
        if key in done_keys:
            continue
        start = time.time()
        try:
            output = runner.generate(str(row["input_image_path"]), str(row["prompt"]))
            error = ""
        except Exception as exc:
            output = ""
            error = repr(exc)
        result = dict(row)
        result.update(
            {
                "model_kind": args.model_kind,
                "model_id": args.model_id,
                "output_text": output,
                "error": error,
                "latency_sec": time.time() - start,
            }
        )
        append_jsonl(output_path, result)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
