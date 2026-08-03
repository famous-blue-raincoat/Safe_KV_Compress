from __future__ import annotations

import datetime
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


DATASET_ALIASES = {
    "aime24": "data/aime24/qwen3_8B_all_context_dataset.jsonl",
    "aime25": "data/aime25/qwen3_8B_all_context_dataset.jsonl",
    "aime26": "data/aime26/qwen3_8B_all_context_dataset.jsonl",
    "gsm8k": "data/gsm8k/qwen3_8B_all_context_dataset.jsonl",
    "gpqa-diamond": "data/gpqa-diamond/qwen3_8B_all_context_dataset.jsonl",
    "medcalc": "data/medcalc/test.jsonl",
    "medxpertqa": "data/medxpertqa/text/qwen3_8B_all_context_dataset.jsonl",
    "medxpertqa-text": "data/medxpertqa/text/qwen3_8B_all_context_dataset.jsonl",
    "ifeval": "data/ifeval/test.jsonl",
    "livecodebench": "data/livecodebench/release_v5/qwen3_8B_all_context_dataset.jsonl",
}


class JsonlDataset(Dataset):
    def __init__(
        self,
        path: str | Path,
        max_samples: int | None = None,
        require_think: bool = False,
    ) -> None:
        self.items: list[dict[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if require_think and not row.get("think"):
                    continue
                self.items.append(row)
                if max_samples is not None and len(self.items) >= max_samples:
                    break

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def safe_collate(batch: list[dict[str, Any]]) -> dict[str, list[Any]]:
    keys: set[str] = set()
    for item in batch:
        keys.update(item.keys())
    return {key: [item.get(key, None) for item in batch] for key in keys}


def ddp_init() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world_size, local_rank = 0, 1, 0

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            timeout=datetime.timedelta(hours=24),
        )

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def ddp_cleanup() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def ddp_barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def scalar(value: Any, default: Any = "") -> Any:
    if isinstance(value, list):
        return value[0] if value else default
    if value is None:
        return default
    return value


def first_value(row: dict[str, Any], *keys: str, default: Any = "") -> Any:
    for key in keys:
        if key in row:
            return scalar(row.get(key), default=default)
    return default


def get_uid(row: dict[str, Any], fallback_idx: int) -> str:
    value = first_value(row, "uid", "id", default=fallback_idx)
    return str(value)


def stable_uid(row: dict[str, Any], fallback_idx: int) -> str:
    uid = first_value(row, "uid", "id", default=None)
    if uid is not None:
        return str(uid)
    text = str(first_value(row, "problem", "question", "Question", default=""))
    return hashlib.md5(f"{text}|{fallback_idx}".encode("utf-8")).hexdigest()


def resolve_data_path(data: str, root: str | Path | None = None) -> str:
    path = Path(data)
    if path.exists():
        return str(path)

    base = Path(root) if root is not None else Path.cwd()
    alias = DATASET_ALIASES.get(data)
    if alias is not None:
        candidate = base / alias
        if candidate.exists():
            return str(candidate)

    return data


def infer_eval_mode(data_arg: str, datapath: str | None = None) -> str:
    haystack = f"{data_arg} {datapath or ''}".lower()
    if "livecodebench" in haystack or "code_generation" in haystack:
        return "livecodebench"
    if "ruler" in haystack:
        return "ruler"
    if "medxpertqa" in haystack:
        return "medxpertqa"
    if "ifeval" in haystack:
        return "ifeval"
    if "medcalc" in haystack:
        return "medcalc"
    return "default"


def get_special_id(tokenizer: AutoTokenizer, text: str) -> int | None:
    token_id = tokenizer.convert_tokens_to_ids(text)
    if token_id is None or token_id == tokenizer.unk_token_id:
        ids = tokenizer.encode(text, add_special_tokens=False)
        return int(ids[0]) if len(ids) == 1 else None
    return int(token_id)


def ensure_think_prefix(prefix: str) -> str:
    if prefix.rstrip().endswith("<think>"):
        return prefix
    return prefix + "<think>"


def apply_chat_template_text(
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    enable_thinking: bool = True,
) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def prompt_parts(row: dict[str, Any], eval_mode: str) -> tuple[str, str, str, dict[str, Any]]:
    problem = str(first_value(row, "problem", "Question", "question", default=""))
    answer = str(first_value(row, "answer", "gt", "Ground Truth Answer", default=""))
    extras: dict[str, Any] = {}

    if eval_mode == "medcalc":
        system_prompt = (
            "You are a helpful assistant for calculating a score for a given patient note. "
            "Please think step-by-step to solve the question and then generate the required score. "
            'Your output should only contain a JSON dict formatted as {"step_by_step_thinking": '
            'str(your_step_by_step_thinking_procress_to_solve_the_question), "answer": '
            "str(short_and_direct_answer_of_the_question)}."
        )
        patient_note = str(first_value(row, "Patient Note", default=""))
        user_content = (
            f"Here is the patient note:\n{patient_note}\n\n"
            f"Here is the task:\n{problem}\n\n"
            'Please directly output the JSON dict formatted as {"step_by_step_thinking": '
            'str(your_step_by_step_thinking_procress_to_solve_the_question), "answer": '
            "str(short_and_direct_answer_of_the_question)}:"
        )
    elif eval_mode == "ifeval":
        system_prompt = "You are a helpful assistant."
        user_content = problem
    elif eval_mode == "livecodebench":
        system_prompt = "You are a helpful competitive programming assistant."
        user_content = (
            "Solve the following competitive programming problem in Python 3.\n\n"
            f"{problem}\n\n"
            "Output requirements (must follow exactly):\n"
            "- After reasoning, provide exactly one final solution.\n"
            "- Put the final solution in one fenced code block marked python.\n"
            "- Do not include explanations or test cases outside the final code block.\n"
            "- If starter code is provided, complete that starter code. Otherwise, write a complete program "
            "that reads from standard input and writes to standard output."
        )
    elif eval_mode == "medxpertqa":
        system_prompt = "You are a careful medical multiple-choice reasoning assistant."
        user_content = (
            "Solve the following expert-level medical multiple-choice question.\n\n"
            f"{problem}\n\n"
            "Output requirements (must follow exactly):\n"
            "- Provide exactly ONE final answer.\n"
            "- The last line MUST be exactly this format, with one option letter:\n"
            "Final Answer\n"
            "\\boxed{answer}"
        )
    else:
        system_prompt = "You are a helpful assistant."
        user_content = (
            "Solve the following problem.\n\n"
            f"{problem}\n\n"
            "Output requirements (must follow exactly):\n"
            "- Provide exactly ONE final answer.\n"
            "- The last line MUST be exactly this format (including the backslash):\n"
            "Final Answer\n"
            "\\boxed{answer}"
        )

    if eval_mode == "ruler":
        user_content = problem
    return system_prompt, user_content, answer, extras


def build_prefix(
    tokenizer: AutoTokenizer,
    row: dict[str, Any],
    eval_mode: str,
    enable_thinking: bool = True,
) -> tuple[str, str, str]:
    system_prompt, user_content, answer, _extras = prompt_parts(row, eval_mode)
    if eval_mode == "ruler":
        prefix = user_content
    else:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        prefix = apply_chat_template_text(tokenizer, messages, enable_thinking=enable_thinking)
    if enable_thinking:
        prefix = ensure_think_prefix(prefix)
    return prefix, str(first_value(row, "problem", "Question", "question", default="")), answer


def extract_think_body_ids(tokenizer: AutoTokenizer, think_text: str) -> list[int]:
    raw_ids = tokenizer(think_text, add_special_tokens=False).input_ids
    open_id = get_special_id(tokenizer, "<think>")
    close_id = get_special_id(tokenizer, "</think>")
    start_idx = 0
    end_idx = len(raw_ids)
    if open_id in raw_ids:
        start_idx = raw_ids.index(open_id) + 1
    if close_id in raw_ids:
        end_idx = raw_ids.index(close_id)
    return [int(token_id) for token_id in raw_ids[start_idx:end_idx]]


def load_existing_uids(base_jsonl: str | Path) -> set[str]:
    base = Path(base_jsonl)
    paths: list[Path] = []
    if base.exists():
        paths.append(base)
    paths.extend(sorted(base.parent.glob(base.name + ".rank*.jsonl")))

    seen: set[str] = set()
    for path in paths:
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    uid = row.get("uid")
                    if uid is not None:
                        seen.add(str(uid))
        except FileNotFoundError:
            continue
    return seen


def model_cache_forward(model: torch.nn.Module, **kwargs: Any):
    kwargs.setdefault("use_cache", True)
    kwargs.setdefault("logits_to_keep", 1)
    try:
        return model(**kwargs)
    except TypeError as exc:
        if "logits_to_keep" not in str(exc):
            raise
        kwargs.pop("logits_to_keep", None)
        return model(**kwargs)


def parse_dtype(dtype: str):
    value = (dtype or "bfloat16").lower()
    if value == "auto":
        return "auto"
    if value in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if value in {"fp16", "float16", "half"}:
        return torch.float16
    if value in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype}")


def load_model_and_tokenizer(
    model_name: str,
    dtype: str = "bfloat16",
    device: torch.device | None = None,
    device_map: str | None = None,
    max_memory_per_gpu: str | None = None,
    attn_implementation: str | None = None,
) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    load_kwargs: dict[str, Any] = {
        "dtype": parse_dtype(dtype),
        "trust_remote_code": True,
    }
    if attn_implementation:
        load_kwargs["attn_implementation"] = attn_implementation
    if device_map:
        load_kwargs["device_map"] = device_map
        load_kwargs["low_cpu_mem_usage"] = True
        if max_memory_per_gpu:
            load_kwargs["max_memory"] = {
                idx: max_memory_per_gpu for idx in range(torch.cuda.device_count())
            }

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs).eval()
    if not device_map and device is not None:
        model = model.to(device)
    for param in model.parameters():
        param.requires_grad_(False)
    return model, tokenizer


def input_device_for(model: torch.nn.Module, fallback: torch.device) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return fallback


def extract_last_boxed(text: str) -> str:
    marker = r"\boxed{"
    start = text.rfind(marker)
    if start < 0:
        return ""
    idx = start + len(marker)
    depth = 1
    while idx < len(text):
        char = text[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
        idx += 1
    return ""


def synthesize_teacher_text_from_truncated(text: str, eval_mode: str) -> str:
    if eval_mode == "livecodebench":
        matches = re.findall(r"```(?:python|py)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if matches:
            return "```python\n" + matches[-1].strip() + "\n```"
        anchors = ["\nimport ", "\nfrom ", "\ndef ", "\nclass Solution", "if __name__"]
        start = max(text.rfind(anchor) for anchor in anchors)
        if start >= 0:
            return "```python\n" + text[start:].strip()[-8000:] + "\n```"
        return text.strip()[-8000:]

    if eval_mode == "ifeval":
        return text.strip()

    boxed = extract_last_boxed(text)
    if boxed:
        return "Final Answer\n" + boxed
    matches = list(re.finditer(r"final\s+answer", text, flags=re.IGNORECASE))
    if matches:
        return text[matches[-1].start() :].strip()[-2000:]
    return ""


def balanced_rank_indices(dataset: JsonlDataset, world_size: int, rank: int, done_uids: set[str]) -> list[int]:
    remaining: list[int] = []
    costs: list[float] = []
    for idx, row in enumerate(dataset.items):
        uid = stable_uid(row, idx)
        if uid in done_uids:
            continue
        remaining.append(idx)
        think = str(row.get("think", ""))
        problem = str(row.get("problem", row.get("Question", row.get("question", ""))))
        costs.append(float(len(think)) + 0.3 * float(len(problem)))

    order = sorted(range(len(remaining)), key=lambda item: costs[item], reverse=True)
    shards: list[list[int]] = [[] for _ in range(world_size)]
    loads = [0.0 for _ in range(world_size)]
    for item in order:
        target = min(range(world_size), key=lambda shard: loads[shard])
        shards[target].append(remaining[item])
        loads[target] += costs[item]
    return shards[rank]
