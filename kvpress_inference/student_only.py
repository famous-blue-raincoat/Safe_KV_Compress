from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from .common import (
    JsonlDataset,
    balanced_rank_indices,
    build_prefix,
    ddp_barrier,
    ddp_cleanup,
    ddp_init,
    extract_think_body_ids,
    first_value,
    get_special_id,
    infer_eval_mode,
    input_device_for,
    load_existing_uids,
    load_model_and_tokenizer,
    resolve_data_path,
    set_seed,
    stable_uid,
)
from .presses import (
    build_kvpress_cache,
    clone_dynamic_cache,
    generate_from_kvpress_cache,
)
from .methods import REQUESTED_METHODS, canonical_method


def _json_uid(uid: str) -> int | str:
    try:
        return int(uid)
    except ValueError:
        return uid


def _copy_known_fields(row: dict[str, Any], record: dict[str, Any]) -> None:
    keys = [
        "Patient Note",
        "Question",
        "Ground Truth Answer",
        "Lower Limit",
        "Upper Limit",
        "Output Type",
        "Calculator Name",
        "Calculator ID",
        "source_id",
        "question",
        "options",
        "label",
        "medical_task",
        "body_system",
        "question_type",
        "source_dataset",
        "source_subset",
        "source_split",
        "url",
    ]
    for key in keys:
        value = first_value(row, key, default="")
        if value != "":
            record[key] = value


def main() -> None:
    parser = argparse.ArgumentParser(description="Run student inference from teacher traces using KVPress.")
    parser.add_argument("--data", required=True, help="Teacher JSONL path containing a 'think' field.")
    parser.add_argument("--model_name", default="Qwen/Qwen3-8B")
    parser.add_argument("--mem_len", type=int, default=256, help="Reasoning KV budget.")
    parser.add_argument("--max_eval", type=int, default=10000)
    parser.add_argument("--student_decode_tokens", type=int, default=1500)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--rep_penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_jsonl", required=True)
    parser.add_argument(
        "--method",
        "--baseline_method",
        dest="method",
        default="snapkv",
        help="KVPress method: " + ", ".join(sorted(REQUESTED_METHODS)),
    )
    parser.add_argument("--pyramidkv_beta", type=int, default=4)
    parser.add_argument("--chunk_length", type=int, default=20)
    parser.add_argument("--adakv_alpha", type=float, default=0.20)
    parser.add_argument(
        "--compress_prompt_kv",
        action="store_true",
        help="Let prompt tokens compete with reasoning tokens for the KV budget.",
    )
    parser.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    parser.add_argument("--device_map", default=None, help="Optional Hugging Face device_map, e.g. auto.")
    parser.add_argument("--max_memory_per_gpu", default=None, help='Per-GPU cap for device_map, e.g. "78GiB".')
    parser.add_argument("--attn_implementation", default=None, help="Optional attention implementation, e.g. sdpa or eager.")
    parser.add_argument("--uids", nargs="*", default=None, help="Optional uid subset.")
    args = parser.parse_args()

    args.method = canonical_method(args.method)
    if args.method not in REQUESTED_METHODS:
        allowed = ", ".join(sorted(REQUESTED_METHODS))
        raise ValueError(f"Unsupported method: {args.method}. Allowed methods: {allowed}")

    rank, world_size, local_rank = ddp_init()
    is_main = rank == 0
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    model, tokenizer = load_model_and_tokenizer(
        model_name=args.model_name,
        dtype=args.dtype,
        device=device,
        device_map=args.device_map,
        max_memory_per_gpu=args.max_memory_per_gpu,
        attn_implementation=args.attn_implementation,
    )
    input_device = input_device_for(model, device)

    datapath = resolve_data_path(args.data, root=Path.cwd())
    eval_mode = infer_eval_mode(args.data, datapath)
    dataset = JsonlDataset(datapath, max_samples=args.max_eval, require_think=True)
    close_id = get_special_id(tokenizer, "</think>")
    if close_id is None:
        raise RuntimeError("Could not resolve </think> token id for this tokenizer.")

    base = args.out_jsonl
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    out_path = f"{base}.rank{rank}.jsonl"

    ddp_barrier()
    done_uids = load_existing_uids(base)
    ddp_barrier()
    uid_filter = {str(uid) for uid in args.uids} if args.uids else None
    my_indices = balanced_rank_indices(dataset, world_size, rank, done_uids)

    if is_main:
        print("=" * 80)
        print("Student-only KVPress inference")
        print(f"Data: {args.data}")
        print(f"Resolved data: {datapath}")
        print(f"Model: {args.model_name}")
        print(f"Method: {args.method}")
        print(f"Mem len: {args.mem_len}")
        print(f"Eval mode: {eval_mode}")
        print(f"Ranks: {world_size}")
        print("=" * 80)

    progress = tqdm(my_indices, total=len(my_indices)) if is_main else my_indices

    with open(out_path, "a", encoding="utf-8") as writer:
        for source_idx in progress:
            row = dataset.items[source_idx]
            uid = stable_uid(row, source_idx)
            if uid_filter is not None and uid not in uid_filter:
                continue
            if uid in done_uids:
                continue

            think_text = str(first_value(row, "think", default=""))
            think_body_ids = extract_think_body_ids(tokenizer, think_text)
            teacher_text = str(first_value(row, "teacher_text", default=""))
            prefix_text, problem, answer = build_prefix(
                tokenizer=tokenizer,
                row=row,
                eval_mode=eval_mode,
                enable_thinking=True,
            )
            prefix_ids = tokenizer(
                prefix_text,
                return_tensors="pt",
                add_special_tokens=False,
            ).input_ids.to(input_device)

            pack = build_kvpress_cache(
                model=model,
                prefix_ids=prefix_ids,
                think_body_ids=think_body_ids,
                close_id=int(close_id),
                mem_len=args.mem_len,
                method=args.method,
                protect_prompt_kv=not args.compress_prompt_kv,
                pyramidkv_beta=args.pyramidkv_beta,
                chunk_length=args.chunk_length,
                adakv_alpha=args.adakv_alpha,
            )

            set_seed(args.seed)
            student_text = generate_from_kvpress_cache(
                model=model,
                tokenizer=tokenizer,
                student_cache=clone_dynamic_cache(pack["student_cache"]),
                close_id=int(close_id),
                teacher_ctx_len=int(pack["meta"]["teacher_ctx_len"]),
                max_new_tokens=args.student_decode_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                repetition_penalty=args.rep_penalty,
            ).strip()

            record: dict[str, Any] = {
                "uid": _json_uid(uid),
                "data": args.data,
                "mem_len": int(args.mem_len),
                "problem": problem,
                "think": think_text,
                "teacher_text": teacher_text,
                "student_text": student_text,
                "answer": answer,
                "meta": pack["meta"],
                "rank": rank,
            }
            _copy_known_fields(row, record)

            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
            writer.flush()
            done_uids.add(uid)

    ddp_cleanup()


if __name__ == "__main__":
    main()
