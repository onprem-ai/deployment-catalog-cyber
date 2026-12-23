# 2026-12-23: upstream SGLang nightly tested on GPUs

The profile with the image `lmsysorg/sglang:nightly-dev-20261119-6b374a55` and the disk Engram adapter
in `container-files/`, deployed unedited through the platform on two RTX PRO 6000 Blackwell. It has
served client load since 2026-12-21.

## Start-up (2026-12-21, UTC)

- Container start 11:43:55, ready 11:49:18: 5 min 23 s, weights already on the machine.
- `row_store.cpp` compiled, and both Engram tables (layers 1 and 14) opened from disk on both ranks.
- The overlay replaced 86 tensors on each rank; the DSpark drafter loaded.

## Client load

Window 2026-12-21 11:44 to 2026-12-23 00:13 UTC, from the control plane's metrics store.

| | Measured |
|---|---|
| Tokens on 2026-12-22 (full day) | 505.6 million input, 10.9 million output |
| Container restarts / OOM kills | 0 / 0 |
| GPU memory, peak per GPU | 91.4 GiB (booked: 94.0 GiB) |
| CPU cores, median / highest | 2.00 / 2.13 |
| Host memory, peak | 15.85 GiB (limit 18G) |

## Capability tests (2026-12-23 00:12 UTC, next to client load)

The platform's fixed requests, each case streamed and not streamed, one run.

| Suite | Passed |
|---|---|
| tools | 25 of 26 |
| chat | 6 of 6 |

- `tool_choice=required` returns structured `tool_calls` with one tool, with several tools, and in every
  turn of a tool loop (6 of 6). A named tool, `none` and parallel calls pass too.
- Failed: `tool_loop_finalizes`, streamed. The first turn ended with no content, no tool call and no
  finish reason. The same case passed without streaming. Not repeated; cause not known.
- Both answers of `tool_result_roundtrip` held a broken character (U+FFFD) next to an emoji. The case
  passes, since it does not check for this.

## Not measured on this image

The README's refusal, security, agentic and needle results.
