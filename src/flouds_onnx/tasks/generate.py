# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.tasks.generate
~~~~~~~~~~~~~~~~~~~~~~~~~~
Text generation from an ``s2s`` or ``llm`` version, exactly as its serving config says:

1. the prompt: the config's ``chat_template``, else the tokenizer's own, else the
   message texts as paragraphs (``role: content`` lines once there is an assistant
   turn), with ``prompt_prefix`` in front;
2. tokenised with truncation to ``tokenizer.max_tokens`` on the configured side;
3. ``generate`` with the attention mask and the ``generation`` settings: greedy when
   ``temperature`` is 0 and ``do_sample`` is off, sampling otherwise;
4. decoded: a seq2seq output is all new text, a decoder output loses the prompt
   tokens; the text is cut at the first ``stop`` string.

Request overrides (D4): ``max_new_tokens``, ``temperature``, ``top_p`` and
``num_beams``, when the version allows them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from flouds_onnx.tasks._common import TaskError, check_overrides, prepare_tokenizer, serving_for

Messages = Union[str, Sequence[Mapping[str, Any]]]


@dataclass(frozen=True)
class Generated:
    text: str
    input_tokens: int
    output_tokens: int
    input_truncated: bool
    finish_reason: str  # "stop" (stop string or end of sequence) or "length"


def to_messages(prompt: Messages) -> List[Dict[str, str]]:
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    messages = []
    for item in prompt:
        role = str(item.get("role") or "user").strip().lower()
        content = item.get("content")
        if isinstance(content, list):  # [{"type": "text", "text": ...}]
            content = "".join(str(part.get("text", "")) for part in content if isinstance(part, Mapping))
        messages.append({"role": role, "content": str(content or "")})
    return messages


def format_prompt(tokenizer: Any, serving: Any, prompt: Messages) -> str:
    """The text the model sees for *prompt*."""
    messages = to_messages(prompt)
    if not any(m["content"].strip() for m in messages):
        raise TaskError("Nothing to generate from: the prompt is empty")
    template = serving.chat_template or getattr(tokenizer, "chat_template", None)
    if template:
        try:
            text = tokenizer.apply_chat_template(
                messages,
                chat_template=serving.chat_template or None,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception as exc:
            raise TaskError(f"The chat template failed: {exc}") from exc
    elif not any(m["role"] == "assistant" for m in messages):
        # An instruction and a text (no conversation): plain paragraphs, so a seq2seq
        # model's prompt_prefix ("summarize: ") reads naturally.
        text = "\n\n".join(m["content"] for m in messages if m["content"].strip())
    else:
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    return f"{serving.prompt_prefix}{text}"


def generate(
    loaded: Any,
    prompt: Messages,
    *,
    serving: Any = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Generated:
    """Generate text for *prompt* (a string or chat messages)."""
    config = serving_for(loaded, serving, ("s2s", "llm"))
    accepted = check_overrides(config, overrides)
    model = getattr(loaded, "seq2seq_model", None)
    if model is None:
        raise TaskError(f"'{getattr(loaded, 'model_name', '?')}' has no generation model")
    tokenizer = prepare_tokenizer(loaded, config)
    text = format_prompt(tokenizer, config, prompt)

    max_tokens = config.tokenizer.max_tokens
    full_length = len(tokenizer(text, truncation=False)["input_ids"])
    encoded = tokenizer(text, truncation=True, max_length=max_tokens, return_tensors="np")
    input_ids = _model_tensor(encoded["input_ids"])
    mask = encoded.get("attention_mask")
    input_len = int(input_ids.shape[-1])

    kwargs = generation_kwargs(config.generation, accepted, tokenizer)
    output = model.generate(input_ids=input_ids, attention_mask=None if mask is None else _model_tensor(mask), **kwargs)
    sequence = [int(i) for i in output[0]]
    decoder = getattr(loaded, "is_causal", False) or getattr(config, "strategy", "seq2seq") == "decoder"
    new_ids = sequence[input_len:] if decoder else sequence
    generated = str(tokenizer.decode(new_ids, skip_special_tokens=True))
    generated, stopped = _cut_at_stop(generated, config.generation.stop)
    produced = int(len(new_ids))
    finish = "stop" if stopped or produced < kwargs["max_new_tokens"] else "length"
    return Generated(
        text=generated.strip(),
        input_tokens=input_len,
        output_tokens=produced,
        input_truncated=full_length > input_len,
        finish_reason=finish,
    )


def generation_kwargs(generation: Any, accepted: Mapping[str, Any], tokenizer: Any) -> Dict[str, Any]:
    """``generate`` arguments from the config's generation settings and the accepted
    overrides; sampling only when asked for (``do_sample`` or a temperature above 0)."""
    temperature = float(accepted.get("temperature", generation.temperature))
    kwargs: Dict[str, Any] = {
        "max_new_tokens": int(accepted.get("max_new_tokens", generation.max_new_tokens)),
        "num_beams": int(accepted.get("num_beams", generation.num_beams)),
        "repetition_penalty": float(generation.repetition_penalty),
    }
    if generation.do_sample or temperature > 0:
        kwargs["do_sample"] = True
        kwargs["temperature"] = temperature if temperature > 0 else 1.0
        kwargs["top_p"] = float(accepted.get("top_p", generation.top_p))
        if generation.top_k:
            kwargs["top_k"] = int(generation.top_k)
    else:
        kwargs["do_sample"] = False
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", None)
    if pad is not None:
        kwargs["pad_token_id"] = int(pad)
    return kwargs


def _model_tensor(values: Any) -> Any:
    """*values* (numpy) as the torch tensor optimum's ``generate`` expects; numpy when
    torch is not installed (the runtimes always have it with optimum)."""
    try:
        import torch
    except ImportError:
        return values
    return torch.from_numpy(values)


def _cut_at_stop(text: str, stops: Sequence[str]) -> "tuple[str, bool]":
    positions = [text.find(s) for s in stops if s and s in text]
    if not positions:
        return text, False
    return text[: min(positions)], True
