from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers.cache_utils import DynamicCache

from .common import input_device_for, model_cache_forward
from .methods import REQUESTED_METHODS, canonical_method, validate_method

try:
    from kvpress.presses.base_press import BasePress
except ImportError:
    class BasePress:  # type: ignore[no-redef]
        pass


def _kvpress_class(kvpress_module: Any, *names: str):
    for name in names:
        if hasattr(kvpress_module, name):
            return getattr(kvpress_module, name)
    raise AttributeError(
        "Installed kvpress does not expose any of: " + ", ".join(names)
    )


def _cache_len(cache: Any) -> int:
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    for key, _value in iter_kv(cache):
        return int(key.shape[2])
    return 0


def iter_kv(cache: Any):
    if isinstance(cache, (tuple, list)):
        for key, value in cache:
            yield key, value
        return
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        for key, value in zip(cache.key_cache, cache.value_cache):
            yield key, value
        return
    for item in cache:
        yield item[0], item[1]


def slice_cache(cache: Any, end: int) -> DynamicCache:
    sliced = DynamicCache()
    for layer_idx, (key, value) in enumerate(iter_kv(cache)):
        sliced_key = key[:, :, :end, :].contiguous()
        sliced_value = value[:, :, :end, :].contiguous()
        if hasattr(sliced, "key_cache") and isinstance(sliced.key_cache, list):
            sliced.key_cache.append(sliced_key)
            sliced.value_cache.append(sliced_value)
        else:
            sliced.update(sliced_key, sliced_value, layer_idx)
    if hasattr(sliced, "_seen_tokens"):
        sliced._seen_tokens = int(end)
    return sliced


def clone_dynamic_cache(cache: Any) -> DynamicCache:
    cloned = DynamicCache()
    for layer_idx, (key, value) in enumerate(iter_kv(cache)):
        cloned_key = key.clone()
        cloned_value = value.clone()
        if hasattr(cloned, "key_cache") and isinstance(cloned.key_cache, list):
            cloned.key_cache.append(cloned_key)
            cloned.value_cache.append(cloned_value)
        else:
            cloned.update(cloned_key, cloned_value, layer_idx)
    if hasattr(cloned, "_seen_tokens"):
        cloned._seen_tokens = _cache_len(cache)
    return cloned


def _slice_position_kwargs(kwargs: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    out = dict(kwargs)
    if "position_embeddings" in out and out["position_embeddings"] is not None:
        cos, sin = out["position_embeddings"]
        out["position_embeddings"] = (cos[:, start:end], sin[:, start:end])
    if "cache_position" in out and out["cache_position"] is not None:
        out["cache_position"] = out["cache_position"][start:end]
    return out


@dataclass
class KeepPrefixSuffixScorerPress(BasePress):
    base_press: Any
    target_len: int
    keep_prefix_len: int
    keep_suffix_len: int = 1

    def post_init_from_model(self, model: torch.nn.Module) -> None:
        if hasattr(self.base_press, "post_init_from_model"):
            self.base_press.post_init_from_model(model)

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        k_len = int(keys.shape[2])
        min_keep = min(k_len, max(0, int(self.keep_prefix_len)) + max(0, int(self.keep_suffix_len)))
        n_kept = min(max(int(self.target_len), min_keep), k_len)
        if n_kept >= k_len:
            return keys, values
        if not hasattr(self.base_press, "score"):
            raise TypeError(
                f"{type(self.base_press).__name__} does not expose score()."
            )

        scores = self.base_press.score(module, hidden_states, keys, values, attentions, kwargs)
        protect = torch.zeros_like(scores, dtype=torch.bool)
        prefix_end = min(max(0, int(self.keep_prefix_len)), k_len)
        protect[:, :, :prefix_end] = True
        if self.keep_suffix_len > 0:
            suffix_start = max(0, k_len - int(self.keep_suffix_len))
            protect[:, :, suffix_start:] = True

        scores = scores.masked_fill(protect, torch.finfo(scores.dtype).max)
        indices = scores.topk(n_kept, dim=-1).indices.sort(dim=-1).values
        indices = indices.unsqueeze(-1).expand(-1, -1, -1, module.head_dim)
        return keys.gather(2, indices).contiguous(), values.gather(2, indices).contiguous()


@dataclass
class KeepPrefixSuffixAdaKVPress(BasePress):
    adakv_press: Any
    target_len: int
    keep_prefix_len: int
    keep_suffix_len: int = 1

    def post_init_from_model(self, model: torch.nn.Module) -> None:
        if hasattr(self.adakv_press, "post_init_from_model"):
            self.adakv_press.post_init_from_model(model)

    @property
    def compression_ratio(self):
        return getattr(self.adakv_press, "compression_ratio", 0.0)

    @compression_ratio.setter
    def compression_ratio(self, value):
        if hasattr(self.adakv_press, "compression_ratio"):
            self.adakv_press.compression_ratio = value

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        k_len = int(keys.shape[2])
        min_keep = min(k_len, int(self.keep_prefix_len) + int(self.keep_suffix_len))
        n_kept = min(max(int(self.target_len), min_keep), k_len)
        if n_kept >= k_len:
            module.masked_key_indices = None
            return keys, values

        body_start = min(max(0, int(self.keep_prefix_len)), k_len)
        body_end = max(body_start, k_len - max(0, int(self.keep_suffix_len)))
        body_len = body_end - body_start
        body_budget = max(0, n_kept - min_keep)
        if body_len <= 0 or body_budget >= body_len:
            module.masked_key_indices = None
            return keys, values

        body_keys = keys[:, :, body_start:body_end, :]
        body_values = values[:, :, body_start:body_end, :]
        if int(hidden_states.shape[1]) == k_len:
            body_hidden = hidden_states[:, body_start:body_end, :]
            body_kwargs = _slice_position_kwargs(kwargs, body_start, body_end)
        else:
            body_hidden = hidden_states[:, -min(body_len, int(hidden_states.shape[1])) :, :]
            body_kwargs = dict(kwargs)

        body_attn = None
        if attentions is not None:
            body_attn = attentions[:, :, body_start:body_end, body_start:body_end]

        scorer = self.adakv_press.press
        old_ratio = getattr(scorer, "compression_ratio", None)
        scorer.compression_ratio = 1.0 - (float(body_budget) / float(body_len))
        try:
            scores = scorer.score(module, body_hidden, body_keys, body_values, body_attn, body_kwargs)
        finally:
            if old_ratio is not None:
                scorer.compression_ratio = old_ratio

        batch_size, num_kv_heads, _ = scores.shape
        alpha = float(getattr(self.adakv_press, "alpha_safeguard", 0.20))
        alpha = min(max(alpha, 0.0), 1.0)
        n_safe = min(max(0, int(body_budget * alpha)), body_budget)
        if n_safe > 0:
            top_indices = torch.topk(scores, n_safe, dim=-1).indices
            scores.scatter_(-1, top_indices, torch.finfo(scores.dtype).max)

        n_pruned = num_kv_heads * (body_len - body_budget)
        if n_pruned <= 0:
            module.masked_key_indices = None
            return keys, values

        flat_scores = scores.reshape(batch_size, -1)
        n_pruned = min(n_pruned, int(flat_scores.shape[1]))
        indices = torch.topk(-flat_scores, n_pruned, dim=1).indices
        flat_indices = indices.flatten()
        batch_indices = (
            torch.arange(batch_size, device=keys.device)
            .unsqueeze(1)
            .expand(-1, n_pruned)
            .flatten()
        )
        head_indices = flat_indices // body_len
        seq_indices = (flat_indices % body_len) + body_start
        module.masked_key_indices = (batch_indices, head_indices, seq_indices)
        return keys, values


@dataclass
class KeepPrefixSuffixChunkKVPress(BasePress):
    chunk_press: Any
    target_len: int
    keep_prefix_len: int
    keep_suffix_len: int = 1
    exact_budget: bool = True

    def post_init_from_model(self, model: torch.nn.Module) -> None:
        if hasattr(self.chunk_press, "post_init_from_model"):
            self.chunk_press.post_init_from_model(model)

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        k_len = int(keys.shape[2])
        min_keep = min(k_len, int(self.keep_prefix_len) + int(self.keep_suffix_len))
        n_kept = min(max(int(self.target_len), min_keep), k_len)
        if n_kept >= k_len:
            return keys, values
        if not hasattr(self.chunk_press, "press") or not hasattr(self.chunk_press.press, "score"):
            raise TypeError("ChunkKV wrapper expects kvpress.ChunkKVPress with a scorer press.")

        middle_start = min(max(0, int(self.keep_prefix_len)), k_len)
        middle_end = max(middle_start, k_len - max(0, int(self.keep_suffix_len)))
        middle_len = middle_end - middle_start
        body_budget = max(0, n_kept - min_keep)
        if middle_len <= 0 or body_budget >= middle_len:
            return keys, values

        body_keys = keys[:, :, middle_start:middle_end, :]
        body_values = values[:, :, middle_start:middle_end, :]
        body_hidden = hidden_states[:, middle_start:middle_end, :]
        body_kwargs = _slice_position_kwargs(kwargs, middle_start, middle_end)
        body_attn = None
        if attentions is not None:
            body_attn = attentions[:, :, middle_start:middle_end, middle_start:middle_end]

        scorer = self.chunk_press.press
        old_ratio = getattr(scorer, "compression_ratio", None)
        scorer.compression_ratio = 1.0 - (float(body_budget) / float(middle_len))
        try:
            scores = scorer.score(module, body_hidden, body_keys, body_values, body_attn, body_kwargs)
        finally:
            if old_ratio is not None:
                scorer.compression_ratio = old_ratio

        token_scores = scores.sum(dim=1)
        batch_size = int(keys.shape[0])
        chunk_len = max(1, int(getattr(self.chunk_press, "chunk_length", 20)))
        num_chunks = (middle_len + chunk_len - 1) // chunk_len
        if body_budget:
            n_chunks_kept = min(num_chunks, max(1, (body_budget + chunk_len - 1) // chunk_len))
        else:
            n_chunks_kept = 0

        prefix = torch.arange(0, middle_start, device=keys.device)
        suffix = torch.arange(middle_end, k_len, device=keys.device)
        selected_by_batch = []
        for batch_idx in range(batch_size):
            if body_budget <= 0:
                body_indices = torch.empty(0, device=keys.device, dtype=torch.long)
            else:
                chunk_scores = []
                chunk_ranges = []
                for chunk_idx in range(num_chunks):
                    start = chunk_idx * chunk_len
                    end = min(start + chunk_len, middle_len)
                    chunk_ranges.append((start, end))
                    chunk_scores.append(token_scores[batch_idx, start:end].mean())
                chunk_scores_tensor = torch.stack(chunk_scores)
                top_chunks = torch.topk(chunk_scores_tensor, n_chunks_kept, dim=0).indices
                body_indices = torch.cat(
                    [
                        torch.arange(
                            chunk_ranges[int(chunk_idx)][0],
                            chunk_ranges[int(chunk_idx)][1],
                            device=keys.device,
                        )
                        for chunk_idx in top_chunks
                    ]
                )

                if self.exact_budget and body_indices.numel() > body_budget:
                    local_scores = token_scores[batch_idx, body_indices]
                    body_indices = body_indices[torch.topk(local_scores, body_budget, dim=0).indices]
                elif self.exact_budget and body_indices.numel() < body_budget:
                    fill_mask = torch.ones(middle_len, device=keys.device, dtype=torch.bool)
                    fill_mask[body_indices] = False
                    fill_candidates = fill_mask.nonzero(as_tuple=False).flatten()
                    fill_n = min(body_budget - int(body_indices.numel()), int(fill_candidates.numel()))
                    if fill_n > 0:
                        fill_scores = token_scores[batch_idx, fill_candidates]
                        fill_indices = fill_candidates[torch.topk(fill_scores, fill_n, dim=0).indices]
                        body_indices = torch.cat([body_indices, fill_indices])

                body_indices = (middle_start + body_indices).sort().values
            selected_by_batch.append(torch.cat([prefix, body_indices, suffix]).sort().values)

        indices = torch.stack(selected_by_batch, dim=0)
        indices = indices.unsqueeze(1).unsqueeze(-1).expand(-1, keys.shape[1], -1, module.head_dim)
        return keys.gather(2, indices).contiguous(), values.gather(2, indices).contiguous()


@dataclass
class KeepPrefixSuffixPyramidKVPress(BasePress):
    base_press: Any
    keep_prefix_len: int
    keep_suffix_len: int = 1

    def post_init_from_model(self, model: torch.nn.Module) -> None:
        if hasattr(self.base_press, "post_init_from_model"):
            self.base_press.post_init_from_model(model)

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        k_len = int(keys.shape[2])
        min_keep = min(k_len, int(self.keep_prefix_len) + int(self.keep_suffix_len))
        if hasattr(self.base_press, "get_layer_budget"):
            n_kept = self.base_press.get_layer_budget(module, k_len)
        else:
            n_kept = round(k_len * (1.0 - float(self.base_press.compression_ratio)))
        n_kept = min(max(int(n_kept), min_keep), k_len)
        if n_kept >= k_len:
            return keys, values

        scores = self.base_press.score(module, hidden_states, keys, values, attentions, kwargs)
        protect = torch.zeros_like(scores, dtype=torch.bool)
        prefix_end = min(max(0, int(self.keep_prefix_len)), k_len)
        protect[:, :, :prefix_end] = True
        if self.keep_suffix_len > 0:
            protect[:, :, max(0, k_len - int(self.keep_suffix_len)) :] = True
        scores = scores.masked_fill(protect, torch.finfo(scores.dtype).max)

        indices = scores.topk(n_kept, dim=-1).indices.sort(dim=-1).values
        indices = indices.unsqueeze(-1).expand(-1, -1, -1, module.head_dim)
        return keys.gather(2, indices).contiguous(), values.gather(2, indices).contiguous()


def make_kvpress_press(
    method: str,
    target_len: int,
    protected_prefix_len: int,
    seq_len: int,
    pyramidkv_beta: int = 4,
    chunk_length: int = 20,
    adakv_alpha: float = 0.20,
) -> tuple[Any, dict[str, Any]]:
    import kvpress

    method = validate_method(method)
    compression_ratio = 1.0 - (float(target_len) / float(seq_len))
    compression_ratio = max(0.0, min(compression_ratio, 0.99))
    meta: dict[str, Any] = {
        "compression_ratio": float(compression_ratio),
    }

    if method == "snapkv":
        cls = _kvpress_class(kvpress, "SnapKVPress")
        base_press = cls(compression_ratio=0.0)
        press = KeepPrefixSuffixScorerPress(base_press, target_len, protected_prefix_len, 1)
    elif method == "streamingllm":
        cls = _kvpress_class(kvpress, "StreamingLLMPress")
        base_press = cls(compression_ratio=0.0)
        press = KeepPrefixSuffixScorerPress(base_press, target_len, protected_prefix_len, 1)
    elif method == "tova":
        cls = _kvpress_class(kvpress, "TOVAPress")
        base_press = cls(compression_ratio=0.0)
        press = KeepPrefixSuffixScorerPress(base_press, target_len, protected_prefix_len, 1)
    elif method == "knorm":
        cls = _kvpress_class(kvpress, "KnormPress", "KNormPress")
        base_press = cls(compression_ratio=0.0)
        press = KeepPrefixSuffixScorerPress(base_press, target_len, protected_prefix_len, 1)
    elif method == "lagkv":
        cls = _kvpress_class(kvpress, "LagKVPress")
        base_press = cls(compression_ratio=0.0)
        press = KeepPrefixSuffixScorerPress(base_press, target_len, protected_prefix_len, 1)
    elif method == "chunkkv":
        chunk_cls = _kvpress_class(kvpress, "ChunkKVPress")
        snap_cls = _kvpress_class(kvpress, "SnapKVPress")
        base_press = chunk_cls(
            press=snap_cls(compression_ratio=0.0),
            chunk_length=max(1, int(chunk_length)),
        )
        press = KeepPrefixSuffixChunkKVPress(base_press, target_len, protected_prefix_len, 1)
        meta["chunk_length"] = int(chunk_length)
    elif method == "adakv":
        adakv_cls = _kvpress_class(kvpress, "AdaKVPress")
        snap_cls = _kvpress_class(kvpress, "SnapKVPress")
        base_press = adakv_cls(
            press=snap_cls(compression_ratio=compression_ratio),
            alpha_safeguard=float(adakv_alpha),
        )
        press = KeepPrefixSuffixAdaKVPress(base_press, target_len, protected_prefix_len, 1)
        meta["adakv_alpha_safeguard"] = float(adakv_alpha)
        meta["cache_length_note"] = "AdaKV may use head-specific masking instead of shortening every head equally."
    elif method == "pyramidkv":
        cls = _kvpress_class(kvpress, "PyramidKVPress")
        base_press = cls(
            compression_ratio=compression_ratio,
            beta=int(pyramidkv_beta),
        )
        press = KeepPrefixSuffixPyramidKVPress(base_press, protected_prefix_len, 1)
        meta["pyramidkv_beta"] = int(pyramidkv_beta)
        for attr in ("window_size", "kernel_size"):
            if hasattr(base_press, attr):
                meta[f"pyramidkv_{attr}"] = int(getattr(base_press, attr))
    else:
        raise AssertionError(f"Unhandled method: {method}")

    return press, meta


@torch.no_grad()
def build_kvpress_cache(
    model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    think_body_ids: list[int],
    close_id: int,
    mem_len: int,
    method: str,
    protect_prompt_kv: bool = True,
    pyramidkv_beta: int = 4,
    chunk_length: int = 20,
    adakv_alpha: float = 0.20,
) -> dict[str, Any]:
    method = validate_method(method)
    device = prefix_ids.device
    prefix_keep_len = int(prefix_ids.shape[1])
    protected_prefix_len = prefix_keep_len if protect_prompt_kv else 0

    full_ids = torch.cat(
        [
            prefix_ids,
            torch.tensor([think_body_ids], dtype=torch.long, device=device),
            torch.tensor([[int(close_id)]], dtype=torch.long, device=device),
        ],
        dim=1,
    )
    seq_len = int(full_ids.shape[1])
    target_len = min(seq_len, protected_prefix_len + max(0, int(mem_len)) + 1)

    if target_len >= seq_len:
        out = model_cache_forward(model, input_ids=full_ids, use_cache=True, return_dict=True)
        meta = {
            "baseline_method": method,
            "compression_applied": False,
            "prefix_keep_len": prefix_keep_len,
            "think_body_len": int(len(think_body_ids)),
            "teacher_ctx_len": seq_len,
            "student_cache_len": _cache_len(out.past_key_values),
            "prompt_protected": bool(protect_prompt_kv),
        }
        return {"student_cache": out.past_key_values, "meta": meta}

    press, press_meta = make_kvpress_press(
        method=method,
        target_len=target_len,
        protected_prefix_len=protected_prefix_len,
        seq_len=seq_len,
        pyramidkv_beta=pyramidkv_beta,
        chunk_length=chunk_length,
        adakv_alpha=adakv_alpha,
    )

    with press(model):
        out = model_cache_forward(model, input_ids=full_ids, use_cache=True, return_dict=True)

    student_cache = out.past_key_values
    if hasattr(student_cache, "_seen_tokens"):
        student_cache._seen_tokens = _cache_len(student_cache)

    meta = {
        "baseline_method": method,
        "compression_applied": True,
        "prefix_keep_len": prefix_keep_len,
        "protected_prefix_keep_len": protected_prefix_len,
        "think_body_len": int(len(think_body_ids)),
        "teacher_ctx_len": seq_len,
        "student_cache_len": _cache_len(student_cache),
        "prompt_protected": bool(protect_prompt_kv),
        "suffix_protected": True,
        "ordered_after_topk": True,
        "think_budget": int(mem_len),
        "budget_scope": "reasoning_only" if protect_prompt_kv else "prompt_plus_reasoning",
    }
    meta.update(press_meta)
    return {"student_cache": student_cache, "meta": meta}


def _apply_repetition_penalty(logits: torch.Tensor, generated: list[int], penalty: float) -> torch.Tensor:
    if penalty == 1.0 or not generated:
        return logits
    logits = logits.clone()
    for token_id in set(generated):
        if logits[0, token_id] < 0:
            logits[0, token_id] *= penalty
        else:
            logits[0, token_id] /= penalty
    return logits


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    top_k: int,
) -> torch.Tensor:
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    next_logits = logits / float(temperature)
    if top_k is not None and top_k > 0:
        values, _ = torch.topk(next_logits, min(int(top_k), next_logits.size(-1)))
        next_logits = next_logits.masked_fill(next_logits < values[:, [-1]], -float("inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative_probs > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        remove = remove.scatter(1, sorted_indices, remove)
        next_logits = next_logits.masked_fill(remove, -float("inf"))

    probs = torch.softmax(next_logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate_from_kvpress_cache(
    model: torch.nn.Module,
    tokenizer: Any,
    student_cache: Any,
    close_id: int,
    teacher_ctx_len: int,
    max_new_tokens: int = 1500,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 20,
    repetition_penalty: float = 1.0,
) -> str:
    fallback_device = next(model.parameters()).device
    device = input_device_for(model, fallback_device)
    past_len = _cache_len(student_cache)
    rolled_back_cache = slice_cache(student_cache, past_len - 1)

    input_ids = torch.tensor([[int(close_id)]], dtype=torch.long, device=device)
    attention_mask = torch.ones(
        (1, _cache_len(rolled_back_cache) + 1),
        dtype=torch.long,
        device=device,
    )
    position_ids = torch.tensor([[int(teacher_ctx_len) - 1]], dtype=torch.long, device=device)

    outputs = model_cache_forward(
        model,
        input_ids=input_ids,
        past_key_values=rolled_back_cache,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=True,
        return_dict=True,
    )
    cache = outputs.past_key_values
    logits = outputs.logits[:, -1, :]
    generated: list[int] = []

    for step in range(max(0, int(max_new_tokens))):
        logits = _apply_repetition_penalty(logits, generated, float(repetition_penalty))
        next_token = _sample_next_token(logits, float(temperature), float(top_p), int(top_k))
        token_id = int(next_token.item())
        generated.append(token_id)
        if tokenizer.eos_token_id is not None and token_id == int(tokenizer.eos_token_id):
            break

        next_position = int(teacher_ctx_len) + step
        attention_mask = torch.ones(
            (1, _cache_len(cache) + 1),
            dtype=torch.long,
            device=device,
        )
        position_ids = torch.tensor([[next_position]], dtype=torch.long, device=device)
        outputs = model_cache_forward(
            model,
            input_ids=next_token.to(device),
            past_key_values=cache,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
            return_dict=True,
        )
        cache = outputs.past_key_values
        logits = outputs.logits[:, -1, :]

    return tokenizer.decode(generated, skip_special_tokens=False)
