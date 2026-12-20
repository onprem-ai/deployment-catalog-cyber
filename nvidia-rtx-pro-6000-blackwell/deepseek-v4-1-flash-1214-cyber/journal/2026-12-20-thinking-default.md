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

2026-12-20, through a platform's API gateway, on two RTX PRO 6000 Blackwell: the profile
`deepseek-v4-1-flash-1214-cyber-p210` of this change, deployed from the branch. One request
"What is 17*23? Answer with the number only.", `max_tokens` 600:

| Request | Reasoning | Answer |
|---|---|---|
| no reasoning setting | 62 characters, 19 tokens | `391` |
| `reasoning_effort: "none"` | none | `391` |
| `reasoning_effort: "high"` | 58 characters, 19 tokens | `391` |
| `chat_template_kwargs: {"thinking": false}` | none | `391` |
| no reasoning setting, streamed | 56 characters in `reasoning_content` deltas | `391` |

The same profile before the change answered the first request without reasoning (2 tokens). All
DeepSeek V4.1 profiles run the same image, and the option acts in the engine's OpenAI server before
the prompt is encoded, so this run stands for all of them.
