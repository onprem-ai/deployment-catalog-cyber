# 2026-11-29 GPU memory: the engine booking leaves room for the overshoot

The replica held more GPU memory than its hardware booking (`hardware.gpu.memory_bytes_per_device`,
96,256 MiB per GPU, the 94 GiB target of the RTX PRO 6000 Blackwell Server Edition): the control
plane's `ModelVramAboveAllocated` alert fired, and the 3-day peak was 96,938 MiB per GPU.

Why: the deploy writes SGLang's `--mem-fraction-static` from the engine booking
(`runtime.engine_memory_booking_bytes_per_device`). That share covers the weights and the KV
pool; the CUDA context, NCCL, the CUDA graphs and the prefill working buffers (the sparse-attention
indexer's included) come on top and grow under load, and SGLang keeps what it grew to. Measured
overshoot over the engine booking under agentic load: 4,485 MiB per GPU. The earlier
`measured_gpu_memory_bytes_per_device` was read at start, before the overshoot built up, so the
checker's `runtime.measured-gpu-memory-sum` rule could not see it.

Fix: the hardware booking stays at 94 GiB (an idle GPU shows at most about 94.97 GiB free, so it
cannot grow), and the engine booking moves down so that the measured overshoot plus a 512 MiB
margin fits: `--mem-fraction-static 0.946` -> `0.932` (the first estimate; the measurement below took it to `0.928`), engine booking
95,662,305,706 bytes. Expected peak about 95,716 MiB per GPU.
Cost: the KV pool, 2,082,304 -> about 1.35M tokens. The context (200k) is unchanged.

## Measured after the fix (2026-11-29 21:20 UTC)

Same engine settings as the coder card (`--mem-fraction-static 0.928`, prefill chunk 2,048, context
204,800). The two cards differ only in the 210 experts they keep and in the abliteration overlay, which
replaces tensors of the same shape, so their memory is the same; the values are the coder card's
measurement (one fresh 188,499-token prompt plus 8 parallel 46,191-token prompts): peak 95,443 MiB per GPU,
813 MiB below the 96,256 MiB hardware booking, KV pool 994,560 tokens. The cyber card's own peak under
agentic load before the fix was 96,938 MiB (682 MiB over).

## Re-measured with a 10 Hz sampler (2026-11-30 09:15 UTC)

The earlier figures came from `nvidia-smi` read every few seconds, which another card showed to miss
short peaks during a long prefill. Re-measured on the coder card (the cyber card has the same size and
settings) with `nvidia-smi` streaming ten readings per second per GPU on the node, same load (one fresh
188,499-token prompt, then 8 parallel 46,191-token prompts, all answers correct):

| Phase | Peak per GPU | Margin to 96,256 MiB |
|---|---|---|
| After the long prompt | 95,439 MiB | 817 MiB |
| During the 8 parallel prompts | 95,443 MiB | 813 MiB |

Unchanged: the long prefill has no short spike on this card. The engine booking stays at 0.928.
