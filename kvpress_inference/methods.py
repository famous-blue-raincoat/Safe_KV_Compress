from __future__ import annotations


REQUESTED_METHODS = {
    "snapkv",
    "streamingllm",
    "tova",
    "knorm",
    "lagkv",
    "chunkkv",
    "adakv",
    "pyramidkv",
}


METHOD_ALIASES = {
    "snap": "snapkv",
    "snap-kv": "snapkv",
    "streaming": "streamingllm",
    "streaming-llm": "streamingllm",
    "streaming_llm": "streamingllm",
    "knorm": "knorm",
    "k-norm": "knorm",
    "k_norm": "knorm",
    "lag-kv": "lagkv",
    "lag_kv": "lagkv",
    "chunk-kv": "chunkkv",
    "chunk_kv": "chunkkv",
    "ada-kv": "adakv",
    "ada_kv": "adakv",
    "pyramid-kv": "pyramidkv",
    "pyramid_kv": "pyramidkv",
}


def canonical_method(method: str) -> str:
    method = (method or "").strip().lower()
    return METHOD_ALIASES.get(method, method)


def validate_method(method: str) -> str:
    method = canonical_method(method)
    if method not in REQUESTED_METHODS:
        allowed = ", ".join(sorted(REQUESTED_METHODS))
        raise ValueError(f"Unsupported method: {method}. Allowed methods: {allowed}")
    return method
