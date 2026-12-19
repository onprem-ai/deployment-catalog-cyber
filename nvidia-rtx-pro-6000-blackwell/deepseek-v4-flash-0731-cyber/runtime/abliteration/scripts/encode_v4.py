"""Thin wrapper over DeepSeek's official V4 prompt encoder.

V4-Flash ships NO HuggingFace chat template -- `tokenizer_config.json` has no
`chat_template` key and there is no `chat_template.jinja`. Prompt construction goes
through `encoding/encoding_dsv4.py` in the model repo instead.

This matters: calling `tokenizer.apply_chat_template` on this model silently falls back
to a generic default format rather than raising, so a capture built on it measures the
model under a prompt format it was never trained on. Always go through here.

Modes (from the 0731 README):
    chat        -> thinking_mode="chat"
    think-high  -> thinking_mode="thinking", reasoning_effort="high"
    think-max   -> thinking_mode="thinking", reasoning_effort="max"
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

_MOD = None

MODES: dict[str, dict[str, Any]] = {
    "chat": {"thinking_mode": "chat", "reasoning_effort": None},
    "think-high": {"thinking_mode": "thinking", "reasoning_effort": "high"},
    "think-max": {"thinking_mode": "thinking", "reasoning_effort": "max"},
}


def load(model_dir: str | Path):
    """Import encoding_dsv4 from the model directory (it is not a pip package)."""
    global _MOD
    if _MOD is not None:
        return _MOD
    path = Path(model_dir) / "encoding" / "encoding_dsv4.py"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. V4 has no HF chat template; the official encoder is "
            "required for correct prompt formatting."
        )
    spec = importlib.util.spec_from_file_location("encoding_dsv4", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_dsv4"] = mod
    spec.loader.exec_module(mod)
    _MOD = mod
    return mod


def encode(model_dir, messages: list[dict], mode: str, tools: list | None = None) -> str:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {sorted(MODES)}")
    m = load(model_dir)
    cfg = MODES[mode]
    msgs = list(messages)
    if tools:
        msgs = [{"role": "system", "content": m.render_tools(tools)}] + msgs
    return m.encode_messages(
        msgs,
        thinking_mode=cfg["thinking_mode"],
        reasoning_effort=cfg["reasoning_effort"],
    )


def parse_completion(model_dir, text: str, mode: str) -> dict:
    """Structured parse of a completion. Returns {} when the output is malformed.

    Malformed-ness is itself the tool-calling signal, so callers distinguish "parsed"
    from "raised" rather than treating a failure as an exception.
    """
    m = load(model_dir)
    tm = MODES[mode]["thinking_mode"]
    try:
        return m.parse_message_from_completion_text(text, thinking_mode=tm)
    except Exception:
        return {}
