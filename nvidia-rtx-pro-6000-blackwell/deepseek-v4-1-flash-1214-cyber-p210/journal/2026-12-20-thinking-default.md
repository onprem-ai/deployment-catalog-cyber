# 2026-12-20: thinking on by default

## Why

DeepSeek V4.1 thinks only when a request asks for it. A request without `reasoning_effort` and
without `chat_template_kwargs: {"thinking": true}` was answered in chat mode, with no reasoning. A
user who deployed the model and tried it in the platform's playground (which sends no reasoning
setting) saw a plain chat model.

## How the engine decides (image `onpremai/sglang-dsv41-disk-engram`, read in its sources)

- `protocol.py`: a request's `reasoning_effort` other than `none` sets `chat_template_kwargs.thinking`
  to true, `none` sets it to false.
- `serving_chat.py`: `--default-chat-template-kwargs` fills in every key a request leaves unset,
  before the prompt is encoded and before the reasoning parser is chosen. A request's own value wins.
- Thinking without an effort uses `SGLANG_DSV41_REASONING_EFFORT`, `high` unless set.
- Not used: `SGLANG_DEFAULT_THINKING=1`. It switches only the prompt encoding; the `deepseek-v41`
  reasoning parser (`DeepSeekV4Detector`, `reasoning_default="explicit_thinking"`) still needs
  `thinking: true` in the request, so the reasoning would land in the answer.

## Change

`compose.yaml`: `--default-chat-template-kwargs '{"thinking": true}'`. Requests that set
`reasoning_effort` or `thinking` behave as before. A request turns thinking off with
`reasoning_effort: "none"` or `chat_template_kwargs: {"thinking": false}`.

The engine's speed is unchanged; the memory values and the benchmark files stay valid. Clients
that sent no reasoning setting now get reasoning tokens before the answer.

## Verification

Pending: a start of this `compose.yaml` with one request each without a setting, with
`reasoning_effort: "none"`, and with `reasoning_effort: "high"`.
