from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList

from .common import (
    JsonlDataset,
    build_prefix,
    ddp_barrier,
    ddp_cleanup,
    ddp_init,
    first_value,
    get_special_id,
    infer_eval_mode,
    input_device_for,
    load_existing_uids,
    load_model_and_tokenizer,
    resolve_data_path,
    set_seed,
    stable_uid,
    synthesize_teacher_text_from_truncated,
)


class PresencePenaltyLogitsProcessor(LogitsProcessor):
    def __init__(self, penalty: float) -> None:
        self.penalty = float(penalty)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.penalty == 0.0 or input_ids.numel() == 0:
            return scores
        scores = scores.clone()
        for batch_idx in range(input_ids.shape[0]):
            seen = torch.unique(input_ids[batch_idx])
            scores[batch_idx, seen] -= self.penalty
        return scores


def _json_uid(uid: str) -> int | str:
    try:
        return int(uid)
    except ValueError:
        return uid


def _copy_known_fields(row: dict[str, Any], eval_mode: str, record: dict[str, Any]) -> None:
    if eval_mode == "medcalc":
        keys = [
            "Patient Note",
            "Question",
            "Ground Truth Answer",
            "Calculator Name",
            "Calculator ID",
            "Upper Limit",
            "Lower Limit",
            "Output Type",
        ]
    elif eval_mode == "livecodebench":
        keys = [
            "release_version",
            "question_title",
            "question_content",
            "platform",
            "question_id",
            "contest_id",
            "contest_date",
            "starter_code",
            "difficulty",
            "public_test_cases",
            "private_test_cases",
            "metadata",
            "source_dataset",
            "source_split",
            "url",
        ]
    elif eval_mode == "medxpertqa":
        keys = [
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
    else:
        keys = []

    for key in keys:
        value = first_value(row, key, default="")
        if value != "":
            record[key] = value


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate full teacher traces.")
    parser.add_argument("--data", required=True, help="JSONL path or local data alias.")
    parser.add_argument("--model_name", default="Qwen/Qwen3-8B")
    parser.add_argument("--max_eval", type=int, default=10000)
    parser.add_argument("--teacher_decode_tokens", type=int, default=12000)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--min_p", type=float, default=0.0)
    parser.add_argument("--presence_penalty", type=float, default=0.0)
    parser.add_argument("--rep_penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out_jsonl", required=True)
    parser.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    parser.add_argument("--device_map", default=None, help="Optional Hugging Face device_map, e.g. auto.")
    parser.add_argument("--max_memory_per_gpu", default=None, help='Per-GPU cap for device_map, e.g. "78GiB".')
    parser.add_argument("--attn_implementation", default=None, help="Optional attention implementation, e.g. sdpa or eager.")
    parser.add_argument("--uids", nargs="*", default=None, help="Optional uid subset.")
    parser.add_argument(
        "--enable_thinking",
        dest="enable_thinking",
        action="store_true",
        default=True,
        help="Use Qwen-style thinking mode. This is the default.",
    )
    parser.add_argument(
        "--disable_thinking",
        dest="enable_thinking",
        action="store_false",
        help="Disable thinking mode in the chat template.",
    )
    parser.add_argument(
        "--write_truncated_missing_close",
        action="store_true",
        help="Write a fallback row when generation reaches the token cap without </think>.",
    )
    args = parser.parse_args()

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
    dataset = JsonlDataset(datapath, max_samples=args.max_eval)
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        drop_last=False,
    )
    my_indices = list(iter(sampler))

    close_id = get_special_id(tokenizer, "</think>") if args.enable_thinking else None
    if args.enable_thinking and close_id is None:
        raise RuntimeError("Could not resolve </think> token id for this tokenizer.")

    base = args.out_jsonl
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    out_path = f"{base}.rank{rank}.jsonl"

    ddp_barrier()
    existing_uids = load_existing_uids(base)
    ddp_barrier()
    uid_filter = {str(uid) for uid in args.uids} if args.uids else None

    if is_main:
        print("=" * 80)
        print("Teacher-only generation")
        print(f"Data: {args.data}")
        print(f"Resolved data: {datapath}")
        print(f"Model: {args.model_name}")
        print(f"Eval mode: {eval_mode}")
        print(f"Ranks: {world_size}")
        print("=" * 80)

    progress = tqdm(my_indices, total=len(my_indices)) if is_main else my_indices
    do_sample = args.temperature > 0.0

    with open(out_path, "a", encoding="utf-8") as writer:
        for source_idx in progress:
            row = dataset.items[source_idx]
            uid = stable_uid(row, source_idx)
            if uid_filter is not None and uid not in uid_filter:
                continue
            if uid in existing_uids:
                continue

            prefix_text, problem, answer = build_prefix(
                tokenizer=tokenizer,
                row=row,
                eval_mode=eval_mode,
                enable_thinking=args.enable_thinking,
            )
            prefix_ids = tokenizer(
                prefix_text,
                return_tensors="pt",
                add_special_tokens=False,
            ).input_ids.to(input_device)

            set_seed(args.seed)
            logits_processors = LogitsProcessorList()
            if args.presence_penalty:
                logits_processors.append(PresencePenaltyLogitsProcessor(args.presence_penalty))

            generation_kwargs: dict[str, Any] = {}
            if do_sample:
                generation_kwargs.update(
                    {
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "top_k": args.top_k,
                    }
                )
                if args.min_p and args.min_p > 0.0:
                    generation_kwargs["min_p"] = args.min_p

            with torch.no_grad():
                outputs = model.generate(
                    input_ids=prefix_ids,
                    attention_mask=torch.ones_like(prefix_ids),
                    max_new_tokens=args.teacher_decode_tokens,
                    do_sample=do_sample,
                    repetition_penalty=args.rep_penalty,
                    logits_processor=logits_processors,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    **generation_kwargs,
                )

            generated_ids = outputs[0, prefix_ids.shape[1] :].tolist()
            truncated_missing_close = False
            if args.enable_thinking:
                try:
                    close_idx = generated_ids.index(int(close_id))
                except ValueError:
                    if not args.write_truncated_missing_close:
                        if is_main:
                            print(f"[teacher-only] skipped uid={uid}: missing </think>")
                        continue
                    truncated_missing_close = True
                    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
                    think_text = "<think>" + generated_text + "</think>"
                    teacher_text = synthesize_teacher_text_from_truncated(generated_text, eval_mode)
                    if is_main:
                        print(f"[teacher-only] wrote uid={uid}: truncated missing </think>")
                else:
                    think_body_ids = generated_ids[:close_idx]
                    teacher_answer_ids = generated_ids[close_idx + 1 :]
                    think_text = "<think>" + tokenizer.decode(think_body_ids, skip_special_tokens=False) + "</think>"
                    teacher_text = tokenizer.decode(teacher_answer_ids, skip_special_tokens=True).strip()
            else:
                generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
                if "</think>" in generated_text:
                    think_text, teacher_text = generated_text.split("</think>", 1)
                    think_text = think_text + "</think>"
                    teacher_text = teacher_text.strip()
                else:
                    think_text = "<think>\n\n</think>"
                    teacher_text = generated_text

            record: dict[str, Any] = {
                "uid": _json_uid(uid),
                "data": args.data,
                "mem_len": 0,
                "problem": problem,
                "think": think_text,
                "teacher_text": teacher_text,
                "student_text": teacher_text,
                "answer": answer,
                "meta": {
                    "teacher_ctx_len": int(prefix_ids.shape[1] + len(generated_ids)),
                    "student_cache_len": int(prefix_ids.shape[1] + len(generated_ids)),
                    "teacher_only": True,
                    "enable_thinking": bool(args.enable_thinking),
                    "truncated_missing_close": bool(truncated_missing_close),
                },
                "rank": rank,
            }
            _copy_known_fields(row, eval_mode, record)

            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
            writer.flush()
            existing_uids.add(uid)

    ddp_cleanup()


if __name__ == "__main__":
    main()
