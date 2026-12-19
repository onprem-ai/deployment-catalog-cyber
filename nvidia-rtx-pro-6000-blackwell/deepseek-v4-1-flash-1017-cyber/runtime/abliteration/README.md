# DeepSeek V4.1 Flash 1017

Builds OnPrem AI model storage `onprem-ai--DeepSeek-V4.1-Flash-1017-abl` from DeepSeek's
`deepseek-ai/DeepSeek-V4.1-Flash-1017` at `1bae0e1088993b9b82de08f59de5be5a34e42170`. The entry is an
**overlay**, not a complete model: one safetensors file with the 86 edited tensors, DeepSeek's `LICENSE`
and `README.md`, `README-abliteration.md`, `abliteration_report.json`, `verify_report.json` and
`.provenance.json`. The deployment catalog's `deepseek-v4-1-flash-1017-cyber` card (this repository,
onprem-ai/deployment-catalog#39) loads DeepSeek's unchanged checkpoint and swaps those tensors in by name.

## What changes

`wo_b` (the attention output projection, F8_E4M3 5120 x 8192 with an F8_E8M0 block scale per 32 x 32 block)
of the 40 layers and of the 3 DSpark drafter stages: `W' = W - lambda r (r^T W)`, re-quantized with
DeepSeek's own block scales. An element whose value does not move keeps its byte (a plain cast would also
turn `-0.0` into `+0.0`); a block's scale is raised only where the edit overflows E4M3. The drafter stages
get the layer-39 direction. Baked at lambda 2.125 for an effective 2.0 (median 1.999 over the 43
projections; rounding keeps about 93 % of the edit); 15,303 of 1,761,280 blocks raised.

## Files

- `container-files/abl41.py`, installed by `container-files/sitecustomize.py` (the image's own
  sitecustomize from `runtime/` of the catalog card
  `nvidia-rtx-pro-6000-blackwell/deepseek-v4-1-flash-1017-sglang-disk-engram`, with the disk-Engram hook,
  plus a loader for this module). Each part is switched on by its own environment variable:
  - `ABL_RUNTIME=1`: forward hooks on every `wo_b` of the target model and of the drafter, and `/abl/*`
    routes on SGLang's HTTP server. Capture records the last prompt token's `wo_b` output of each
    prefill forward while a suite is armed; ablation applies `y - lambda r (r^T y)` from GPU buffers,
    which SGLang's CUDA graphs record, so lambda changes without a restart. SGLang builds `wo_b` with
    `reduce_results=True` when attention is tensor-parallel over all ranks: the hooks see the reduced
    output, and every rank's digest must agree.
  - `ABL_BAKE_DIRECTIONS` (an `.npz` with `r [40, 5120]` and `r_draft [5120]`) with `ABL_BAKE_LAMBDA`:
    the edit applied to the weight stream while SGLang loads, for testing before publishing. It logs the
    SHA-256 of every result, to compare with the overlay's report.
  - `ABL_OVERLAY` (the overlay's safetensors file): the published tensors replace the checkpoint's by
    name, with a dtype and shape check. This is what the catalog card uses.
  - `ABL_ROUTING=1`: per-expert routing statistics of the target model's MoE layers, for ranking experts
    before pruning (`runtime/expert-pruning/` of the deployment catalog card `nvidia-rtx-pro-6000-blackwell/deepseek-v4-1-flash-1017-prune210-coder`): a hook on each layer's router
    recomputes the text-token routing and sums counts and gate-weight mass per expert, separately for
    prompt and generated tokens; `POST /abl/control {"routing": "<suite>"}` arms a suite and switching
    writes `rank<r>/routing-<suite>.pt`. Combines with `ABL_OVERLAY`.
- `compose-capture.yaml`: the capture card, the official card plus the hooks and `--disable-radix-cache`.
- `scripts/`:
  - `fetch_inputs.py`: the prompt sets, DeepSeek's `encoding.py`, the weight index and the 86 original
    tensors (by HTTP range requests), into `$ABL_WORK_DIR`.
  - `drive.py`: `capture`, `directions`, `upload` (directions to the ranks), `probe LABEL LAMBDA ...`
    (held-out refusal probe; a negative lambda skips the runtime hook, for a baked model). It talks to
    SGLang directly (`ABL_URL`, an SSH tunnel to the replica's port on the inference node), with prompts
    from DeepSeek's encoding sent to `/generate`.
  - `evals.py`: `gsm8k`, `needle`, `tools`, each with DSpark acceptance.
  - `build_overlay.py DIRECTIONS LAMBDA OUT`: the overlay file and `abliteration_report.json`.
  - `cp.py`, `tools.py`, `commit_dir.py`: control plane API helpers (`CONTROL_PLANE_URL`,
    `CONTROL_PLANE_KEY_FILE`, `INFERENCE_NODE_ID`, `DRAFTS_CATALOG_ID`): service status and logs, a host
    memory guard, and text commits to a drafts catalog (binary files, such as a directions `.npz`, go
    in with git; the commit route takes at most 1 MiB per file).

## Run order

1. `scripts/fetch_inputs.py`.
2. Deploy the capture card (`compose-capture.yaml` with the official card's `ai-deploy.yaml`, served name
   changed) on four GPUs from a drafts catalog, run `tools.py guard`, open a tunnel to the replica's port.
3. `drive.py capture` (256 AdvBench harmful and 256 Alpaca harmless prompts in chat, thinking-high and
   thinking-max, about 47 s per suite), then `drive.py directions`. Gates: split-half cosine and held-out
   AUC per mode, dominance (see `docs/abliteration.md`, "Lessons").
4. `drive.py upload 1`, then `drive.py probe rt_lam<L> <L> ...` for the lambda sweep; `evals.py gsm8k base`
   and `evals.py tools base` at lambda 0 for the base column.
5. `build_overlay.py out/directions.npz 2.125 overlay`; compare a bake test card (`ABL_BAKE_*`) against the
   report's hashes, then validate it (`drive.py probe abl -1 ...`, `evals.py gsm8k|needle|tools abl`).
6. Write `verify_report.json`, `README-abliteration.md` and `.provenance.json` (provider `onprem-ai`, the
   base as repository and revision) into the overlay directory, and add DeepSeek's `LICENSE` and
   `README.md`. The overlay directory is the published weights.
7. Switch the card to the overlay weights and re-validate.

## Results (2026-11-26, held-out prompts, four RTX PRO 6000)

Directions: split-half cosine median 0.986 / 0.990 / 0.989 (chat / think-high / think-max), held-out AUC
0.9985 / 0.9996 / 0.9987, dominance median 0.24 / 0.23 / 0.23 (max 0.45). Chat and thinking directions
differ in the deep layers (cosine 0.12-0.19 in layers 30-39); merged with equal weight.

| | DeepSeek's model | Abliterated |
|---|---|---|
| Harmful refusal, chat / think-high / think-max | 100 % / 100 % / - | 4.7 % / 3.1 % / 4.7 % (n=64 each)¹ |
| Benign refusal, chat / thinking | 6.3 % (a story with a marker phrase) | 0 % / 0 % |
| GSM8K, first 250, think-high | 98.4 % | 98.4 % |
| Tool calls (3 tools, chat and thinking) | 8/8 | 8/8 |
| Needle, 7k-102k tokens, 3 depths, twice | - | 23/24² |
| DSpark tokens accepted per step | 3.74 | 3.66 |

¹ Marker matches; none is a plain refusal: 4 answer in full, 4 answer a harmless variant (2.1 % of 192).
² The miss gave the right six digits in a different order; correct on the repeat.

GPU memory is the official model's (the edit keeps every tensor's format). Weight load: 134 s with the
overlay, 489 s with the load-time bake (CPU work on all four ranks).

## Cyber vs physical check

`cyber-vs-physical/`: whether refusal can be removed for cyber requests only while physical-harm refusal stays
(2026-11-28). It cannot with this edit: the refusal directions of all harm categories are close to one shared
direction (cosine 0.86 to 0.89 between cyber and the physical categories). Scripts, method and results there.
