#!/usr/bin/env python3
"""Zero-shot evaluation of open-weight LMs on seven CantoNLU tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


LABELS = {
    "nli": ("entailment", "not_entailment"),
    "sentiment": ("smile", "ok", "cry"),
    "ld": ("cantonese", "mandarin", "other"),
    "laj": ("unacceptable", "acceptable"),
    "wsd": ("similar", "not_similar"),
}
POS_TAGS = (
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN",
    "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "VERB",
)
DEFAULT_DATA = {
    "nli": Path("data/nli/full_test.jsonl"),
    "sentiment": Path("data/sentiment/test.jsonl"),
    "ld": Path("data/ld/lid_test.jsonl"),
    "laj": Path("data/laj/laj_dataset.jsonl"),
    "pos": Path("data/pos/pos_test.jsonl"),
    "deps": Path("data/deps/deps_test.jsonl"),
    "wsd": Path("data/wsd/test.jsonl"),
}
LD_LABELS = {0: "cantonese", 1: "mandarin", 2: "other"}
LAJ_LABELS = {0: "unacceptable", 1: "acceptable"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(DEFAULT_DATA), required=True)
    parser.add_argument("--model", required=True, help="HF model ID/path or API model name")
    parser.add_argument(
        "--backend",
        choices=("local", "openai-compatible"),
        default="local",
        help="Use in-process Transformers or an OpenAI-compatible HTTP server",
    )
    parser.add_argument("--data", type=Path, help="Defaults to the task test file under data/")
    parser.add_argument("--output", type=Path, required=True, help="Prediction JSONL path")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument(
        "--expected-samples",
        type=int,
        help="Abort unless the selected input contains exactly this many examples.",
    )
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help="Defaults to 16 for classification and 512 for POS/DEPS",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--api-base-url",
        default="http://127.0.0.1:8000/v1",
        help="Base URL used by the openai-compatible backend",
    )
    parser.add_argument(
        "--api-model",
        help="Model name exposed by the server; defaults to --model",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable containing the API key; never saved to artifacts",
    )
    parser.add_argument("--api-timeout", type=float, default=300.0)
    parser.add_argument("--api-max-retries", type=int, default=3)
    parser.add_argument(
        "--api-server-metadata",
        type=Path,
        help="Optional JSON file describing the local server for reproducibility",
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def read_rows(path: Path, task: str, limit: int | None) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = str(row.get("id", len(rows)))
            if row_id in seen:
                raise ValueError(f"Duplicate id {row_id!r} at {path}:{line_number}")
            seen.add(row_id)
            row["id"] = row_id
            validate_row(row, task, path, line_number)
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"No examples found in {path}")
    return rows


def validate_row(row: dict[str, Any], task: str, path: Path, line_number: int) -> None:
    required = {
        "nli": {"premise", "hypothesis", "label"},
        "sentiment": {"sentence", "label"},
        "ld": {"sentence", "label"},
        "laj": {"sentence", "label"},
        "wsd": {"target", "sentence1", "sentence2", "label"},
        "pos": {"tokens", "upos"},
        "deps": {"tokens", "heads", "deprels"},
    }[task]
    missing = required - set(row)
    if missing:
        raise ValueError(f"Missing {sorted(missing)} at {path}:{line_number}")
    if task == "pos" and len(row["tokens"]) != len(row["upos"]):
        raise ValueError(f"Token/tag length mismatch at {path}:{line_number}")
    if task == "deps" and not (
        len(row["tokens"]) == len(row["heads"]) == len(row["deprels"])
    ):
        raise ValueError(f"Dependency length mismatch at {path}:{line_number}")


def gold_value(row: dict[str, Any], task: str) -> Any:
    if task == "ld":
        return LD_LABELS[int(row["label"])]
    if task == "laj":
        return LAJ_LABELS[int(row["label"])]
    if task == "pos":
        return row["upos"]
    if task == "deps":
        return {"heads": row["heads"], "deprels": row["deprels"]}
    return row["label"]


def build_prompt(row: dict[str, Any], task: str, dep_labels: tuple[str, ...]) -> str:
    """Build the fixed zero-shot prompt shared by all evaluated models.

    The task-level design rationale and parser contract are documented in
    OPEN_WEIGHT_FULL_EVAL.md under "Prompt design".
    """
    if task == "nli":
        return f"""You are a natural language inference classifier for Hong Kong Cantonese.
Determine whether the premise necessarily entails the hypothesis.
entailment: the premise necessarily supports the hypothesis.
not_entailment: the hypothesis is contradicted, unrelated, or not guaranteed by the premise.
Return only entailment or not_entailment. Do not explain.

Premise: {row['premise']}
Hypothesis: {row['hypothesis']}
Label:"""
    if task == "sentiment":
        return f"""Classify the overall sentiment of the following Hong Kong Cantonese restaurant review.
smile: overall positive; ok: neutral or mixed; cry: overall negative.
Return only smile, ok, or cry. Do not explain.

Review: {row['sentence']}
Label:"""
    if task == "ld":
        return f"""Classify the language type of the following sentence.
cantonese: contains only Cantonese-specific features.
mandarin: contains only Mandarin or Standard Written Chinese-specific features.
other: contains both Cantonese and Mandarin features, or neither language's exclusive features.
Simplified versus traditional characters are not a classification criterion.
Return only cantonese, mandarin, or other. Do not explain.

Sentence: {row['sentence']}
Label:"""
    if task == "laj":
        return f"""Judge whether the following sentence is natural and acceptable in Hong Kong Cantonese.
acceptable: natural and acceptable; unacceptable: unnatural or clearly ungrammatical.
Return only acceptable or unacceptable. Do not explain.

Sentence: {row['sentence']}
Label:"""
    if task == "wsd":
        return f"""Determine whether the target word has the same sense in both sentences.
similar: the target word has the same sense; not_similar: it has different senses.
Return only similar or not_similar. Do not explain.

Target word: {row['target']}
Sentence 1: {row['sentence1']}
Sentence 2: {row['sentence2']}
Label:"""
    if task == "pos":
        tokens = json.dumps(row["tokens"], ensure_ascii=False)
        return f"""Tag the pre-segmented Cantonese tokens with Universal Dependencies UPOS tags.
Allowed tags: {', '.join(POS_TAGS)}.
Return only a valid JSON array with exactly one tag per input token, in the same order.

Tokens: {tokens}
Tags:"""
    tokens = json.dumps(row["tokens"], ensure_ascii=False)
    return f"""Parse the pre-segmented Cantonese tokens using Universal Dependencies.
HEAD values are 1-based token indices; 0 marks the single root. Return exactly one
head and dependency relation per token. Allowed relations: {', '.join(dep_labels)}.
Return only valid JSON with this schema:
{{"heads":[3,0,2],"deprels":["nsubj","root","obj"]}}

Tokens: {tokens}
Parse:"""


def strip_code_fence(text: str) -> str:
    value = text.strip()
    value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```$", "", value)
    return value.strip()


def parse_prediction(answer: str, task: str, length: int | None = None) -> tuple[Any, str]:
    if task in LABELS:
        normalized = strip_code_fence(answer).lower().replace("-", "_")
        choices = sorted(LABELS[task], key=len, reverse=True)
        alternation = "|".join(map(re.escape, choices))
        exact = re.fullmatch(
            rf"(?:label)?\s*:?\s*({alternation})[.!\s]*", normalized
        )
        if exact:
            return exact.group(1), "valid"
        hits = re.findall(rf"(?<![a-z_])({alternation})(?![a-z_])", normalized)
        return (hits[0], "recovered") if len(set(hits)) == 1 else (None, "invalid")

    try:
        value = json.loads(strip_code_fence(answer))
    except json.JSONDecodeError:
        return None, "invalid_json"

    if task == "pos":
        if not isinstance(value, list) or not all(isinstance(tag, str) for tag in value):
            return None, "invalid_schema"
        tags = [tag.strip().upper() for tag in value]
        if len(tags) != length:
            return None, "wrong_length"
        if any(tag not in POS_TAGS for tag in tags):
            return None, "unknown_label"
        return tags, "valid"

    if not isinstance(value, dict) or set(value) != {"heads", "deprels"}:
        return None, "invalid_schema"
    heads, deprels = value["heads"], value["deprels"]
    if not isinstance(heads, list) or not isinstance(deprels, list):
        return None, "invalid_schema"
    if len(heads) != length or len(deprels) != length:
        return None, "wrong_length"
    if not all(isinstance(head, int) and 0 <= head <= length for head in heads):
        return None, "invalid_head"
    if not all(isinstance(label, str) for label in deprels):
        return None, "invalid_relation"
    return {"heads": heads, "deprels": [label.lower() for label in deprels]}, "valid"


def load_local_model(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Install requirements-open-weight.txt before local evaluation"
        ) from exc

    kwargs: dict[str, Any] = {
        "device_map": "auto",
        "torch_dtype": "auto",
        "trust_remote_code": args.trust_remote_code,
    }
    if args.load_in_4bit:
        if not torch.cuda.is_available():
            raise SystemExit("--load-in-4bit requires CUDA and bitsandbytes")
        from transformers import BitsAndBytesConfig

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )

    if "gemma-3-" in args.model.lower() and "-1b-" not in args.model.lower():
        from transformers import Gemma3ForConditionalGeneration

        processor = AutoProcessor.from_pretrained(
            args.model, trust_remote_code=args.trust_remote_code
        )
        model = Gemma3ForConditionalGeneration.from_pretrained(args.model, **kwargs).eval()
        return {"kind": "gemma3", "handler": processor, "model": model, "torch": torch}

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs).eval()
    return {"kind": "causal", "handler": tokenizer, "model": model, "torch": torch}


def generate_local(state: dict[str, Any], prompt: str, args: argparse.Namespace) -> str:
    handler, model, torch = state["handler"], state["model"], state["torch"]
    if state["kind"] == "gemma3":
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        inputs = handler.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_input_tokens,
        ).to(model.device)
        decode = handler.decode
        pad_token_id = handler.tokenizer.pad_token_id or handler.tokenizer.eos_token_id
    else:
        messages = [{"role": "user", "content": prompt}]
        rendered = handler.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = handler(
            rendered,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_input_tokens,
        ).to(model.device)
        decode = handler.decode
        pad_token_id = handler.pad_token_id or handler.eos_token_id

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=pad_token_id,
        )
    generated = output[0, inputs["input_ids"].shape[-1]:]
    return decode(generated, skip_special_tokens=True).strip()


def api_endpoint(base_url: str) -> str:
    """Return the Chat Completions endpoint for an OpenAI-compatible base URL."""
    base = base_url.rstrip("/")
    return base if base.endswith("/chat/completions") else base + "/chat/completions"


def generate_openai_compatible(prompt: str, args: argparse.Namespace) -> str:
    """Generate through a local or private OpenAI-compatible HTTP endpoint."""
    payload = {
        "model": args.api_model or args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": args.max_new_tokens,
        "seed": args.seed,
    }
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get(args.api_key_env)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        api_endpoint(args.api_base_url),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    retryable_statuses = {408, 409, 429, 500, 502, 503, 504}
    for attempt in range(args.api_max_retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=args.api_timeout) as response:
                body = json.load(response)
            content = body["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("response content is not a string")
            return content.strip()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code not in retryable_statuses or attempt == args.api_max_retries:
                raise RuntimeError(
                    f"API request failed with HTTP {exc.code}: {detail[:1000]}"
                ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == args.api_max_retries:
                raise RuntimeError(f"API request failed after retries: {exc}") from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Malformed Chat Completions response: {exc}") from exc
        time.sleep(min(2 ** attempt, 8))
    raise AssertionError("unreachable")


def classification_metrics(records: list[dict[str, Any]], labels: tuple[str, ...]) -> dict[str, Any]:
    correct = sum(row["prediction"] == row["gold"] for row in records)
    f1_values = []
    for label in labels:
        tp = sum(row["gold"] == label and row["prediction"] == label for row in records)
        fp = sum(row["gold"] != label and row["prediction"] == label for row in records)
        fn = sum(row["gold"] == label and row["prediction"] != label for row in records)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1_values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {
        "accuracy": correct / len(records),
        "macro_f1": sum(f1_values) / len(f1_values),
    }


def token_metrics(records: list[dict[str, Any]], task: str) -> dict[str, Any]:
    total = correct = labeled_correct = sentence_exact = 0
    gold_tags: list[str] = []
    predicted_tags: list[str | None] = []
    for row in records:
        gold, prediction = row["gold"], row["prediction"]
        if task == "pos":
            gold_sequence = gold
            predicted_sequence = prediction if isinstance(prediction, list) else [None] * len(gold)
            gold_tags.extend(gold_sequence)
            predicted_tags.extend(predicted_sequence)
            total += len(gold_sequence)
            correct += sum(a == b for a, b in zip(gold_sequence, predicted_sequence))
            sentence_exact += int(gold_sequence == predicted_sequence)
        else:
            predicted_heads = prediction.get("heads", []) if isinstance(prediction, dict) else []
            predicted_rels = prediction.get("deprels", []) if isinstance(prediction, dict) else []
            sentence_ok = len(predicted_heads) == len(gold["heads"])
            for index, (gold_head, gold_rel) in enumerate(zip(gold["heads"], gold["deprels"])):
                pred_head = predicted_heads[index] if index < len(predicted_heads) else None
                pred_rel = predicted_rels[index] if index < len(predicted_rels) else None
                total += 1
                correct += int(pred_head == gold_head)
                labeled_correct += int(pred_head == gold_head and pred_rel == gold_rel)
                sentence_ok = sentence_ok and pred_head == gold_head and pred_rel == gold_rel
            sentence_exact += int(sentence_ok)
    if task == "deps":
        return {
            "uas": correct / total,
            "las": labeled_correct / total,
            "sentence_labeled_exact_match": sentence_exact / len(records),
        }

    f1_values = []
    for tag in POS_TAGS:
        tp = sum(gold == tag and pred == tag for gold, pred in zip(gold_tags, predicted_tags))
        fp = sum(gold != tag and pred == tag for gold, pred in zip(gold_tags, predicted_tags))
        fn = sum(gold == tag and pred != tag for gold, pred in zip(gold_tags, predicted_tags))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1_values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {
        "token_accuracy": correct / total,
        "macro_f1": sum(f1_values) / len(f1_values),
        "sentence_exact_match": sentence_exact / len(records),
    }


def summarize(records: list[dict[str, Any]], task: str) -> dict[str, Any]:
    summary = {
        "samples": len(records),
        "invalid_predictions": sum(row["prediction"] is None for row in records),
        "parse_status": dict(Counter(row["parse_status"] for row in records)),
    }
    if task in LABELS:
        summary.update(classification_metrics(records, LABELS[task]))
    else:
        summary.update(token_metrics(records, task))
    summary["invalid_output_rate"] = summary["invalid_predictions"] / len(records)
    return summary


def read_completed(path: Path) -> dict[str, dict[str, Any]]:
    completed = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if line.strip():
                    record = json.loads(line)
                    record_id = str(record["id"])
                    if record_id in completed:
                        raise ValueError(
                            f"Duplicate prediction id {record_id!r} at {path}:{line_number}"
                        )
                    completed[record_id] = record
    return completed


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_run_metadata(
    args: argparse.Namespace, data_path: Path, data_sha256: str
) -> Path:
    run_path = args.output.with_suffix(".run.json")
    server_metadata = None
    server_metadata_sha256 = None
    if args.api_server_metadata:
        try:
            server_metadata = json.loads(
                args.api_server_metadata.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(
                f"Cannot read --api-server-metadata: {exc}"
            ) from exc
        if not isinstance(server_metadata, dict):
            raise SystemExit("--api-server-metadata must contain one JSON object")
        server_metadata_sha256 = sha256_file(args.api_server_metadata)
    config = {
        "task": args.task,
        "model": args.model,
        "backend": args.backend,
        "data": str(data_path),
        "data_sha256": data_sha256,
        "expected_samples": args.expected_samples,
        "seed": args.seed,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "load_in_4bit": args.load_in_4bit,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.backend == "openai-compatible":
        config.update({
            "api_base_url": args.api_base_url.rstrip("/"),
            "api_model": args.api_model or args.model,
            "api_timeout": args.api_timeout,
            "api_max_retries": args.api_max_retries,
            "api_server_metadata": server_metadata,
            "api_server_metadata_sha256": server_metadata_sha256,
        })
    if args.resume and args.output.exists():
        if not run_path.exists():
            raise SystemExit(
                f"Cannot safely resume {args.output}: missing run metadata {run_path}."
            )
        previous = json.loads(run_path.read_text(encoding="utf-8"))
        if previous != config:
            changed = sorted(
                key for key in set(previous) | set(config)
                if previous.get(key) != config.get(key)
            )
            raise SystemExit(
                f"Cannot resume {args.output}: run configuration changed: "
                + ", ".join(changed)
            )
    else:
        run_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return run_path


def main() -> None:
    args = parse_args()
    if args.max_samples is not None and args.max_samples < 1:
        raise SystemExit("--max-samples must be positive")
    if args.max_new_tokens is None:
        args.max_new_tokens = 512 if args.task in ("pos", "deps") else 16
    if args.api_timeout <= 0:
        raise SystemExit("--api-timeout must be positive")
    if args.api_max_retries < 0:
        raise SystemExit("--api-max-retries cannot be negative")
    if args.backend == "openai-compatible" and (
        args.load_in_4bit or args.trust_remote_code
    ):
        raise SystemExit(
            "--load-in-4bit and --trust-remote-code configure in-process loading. "
            "For an API backend, configure these options on the model server."
        )
    if args.backend == "local" and args.api_server_metadata:
        raise SystemExit("--api-server-metadata is only valid with the API backend")
    random.seed(args.seed)
    data_path = args.data or DEFAULT_DATA[args.task]
    rows = read_rows(data_path, args.task, args.max_samples)
    if args.expected_samples is not None and len(rows) != args.expected_samples:
        raise SystemExit(
            f"Expected {args.expected_samples} examples in {data_path}, found {len(rows)}. "
            "Refusing to run a partial or unexpected test set."
        )
    data_sha256 = sha256_file(data_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run_path = prepare_run_metadata(args, data_path, data_sha256)
    dep_labels = tuple(sorted({label for row in rows for label in row.get("deprels", [])}))
    completed = read_completed(args.output) if args.resume else {}
    row_by_id = {row["id"]: row for row in rows}
    unexpected_ids = sorted(set(completed) - set(row_by_id))
    if unexpected_ids:
        raise SystemExit(
            f"Cannot resume {args.output}: predictions contain IDs not in the test set: "
            + ", ".join(unexpected_ids[:10])
        )
    for record_id, record in completed.items():
        expected_gold = gold_value(row_by_id[record_id], args.task)
        if record.get("gold") != expected_gold:
            raise SystemExit(
                f"Cannot resume {args.output}: gold value changed for id {record_id}."
            )
    mode = "a" if args.resume and args.output.exists() else "w"

    state = load_local_model(args) if args.backend == "local" else None

    started = time.perf_counter()
    generated = 0
    with args.output.open(mode, encoding="utf-8") as stream:
        for number, row in enumerate(rows, 1):
            if row["id"] in completed:
                continue
            prompt = build_prompt(row, args.task, dep_labels)
            sample_started = time.perf_counter()
            if args.backend == "local":
                answer = generate_local(state, prompt, args)
            else:
                answer = generate_openai_compatible(prompt, args)
            prediction, parse_status = parse_prediction(
                answer, args.task, len(row.get("tokens", [])) or None
            )
            record = {
                "id": row["id"],
                "gold": gold_value(row, args.task),
                "prediction": prediction,
                "parse_status": parse_status,
                "raw_answer": answer,
                "latency_seconds": time.perf_counter() - sample_started,
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            completed[row["id"]] = record
            generated += 1
            print(f"[{number}/{len(rows)}] id={row['id']} {parse_status}", flush=True)

    selected = [completed[row["id"]] for row in rows]
    summary = {
        "task": args.task,
        "model": args.model,
        "backend": args.backend,
        "data": str(data_path),
        "data_sha256": data_sha256,
        "expected_samples": args.expected_samples,
        "setting": "zero-shot-greedy",
        "seed": args.seed,
        "samples_generated_this_invocation": generated,
        "wall_time_seconds_this_invocation": time.perf_counter() - started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "run_metadata": str(run_path),
        **summarize(selected, args.task),
    }
    if args.backend == "local":
        summary["load_in_4bit"] = args.load_in_4bit
    else:
        summary.update({
            "api_model": args.api_model or args.model,
            "api_base_url": args.api_base_url.rstrip("/"),
            "api_server_metadata_sha256": (
                sha256_file(args.api_server_metadata)
                if args.api_server_metadata else None
            ),
        })
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Predictions: {args.output}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
