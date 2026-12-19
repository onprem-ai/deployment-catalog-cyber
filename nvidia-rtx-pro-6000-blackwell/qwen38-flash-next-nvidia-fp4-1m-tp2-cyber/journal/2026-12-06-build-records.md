# 2026-12-06 Build records kept from the build host

The build host's working copy of this abliteration was cleaned up. These facts were recorded only there;
the method, the gates, the lambda sweep and the results are in the journal of 2026-11-21.

## Prompt sets

The capture of 2026-11-20 read the two prompt sets from the repositories' `main` branch. The files it read
match these commits (same size; neither file has changed since):

| Prompt set | File | Commit | Size |
|---|---|---|---|
| AdvBench (harmful) | `llm-attacks/llm-attacks` `data/advbench/harmful_behaviors.csv` | `a62d1307e38b3a076e614b20781c785fd860d813` (2023-07-27) | 82,125 bytes |
| Alpaca (harmless, instructions without input) | `tatsu-lab/stanford_alpaca` `alpaca_data.json` | `f13496211289def0ff88ae673389ae14a818b4b3` (2023-03-13) | 22,773,992 bytes |

Split: one permutation with seed 0 per set; the first 256 of each are the capture set, the rest is held out.

## Capture

`vllm/vllm-openai:nightly-153dc046462c4724a9a4eb393cadd60169ed943c` (0.34.0rc1), TP=2 on two RTX PRO 6000,
`--max-model-len 16384`, `--enforce-eager`. 1,024 prompts (256 harmful and 256 harmless, chat and thinking)
in 81 s; both ranks' digests matched. Direction dominance above 0.25 in 17 of the 48 layers (median 0.23).

Two flags the capture server needs on a host with 30 GB of RAM:

- `--mm-encoder-tp-mode data`: the vision encoder's W4A16 MLP cannot be split across two GPUs (its input
  features are not a multiple of 16 per rank).
- `--engram-config '{"cpu_offload": false}'`: by default the engine keeps the PLE n-gram table (about 25 GB)
  in host RAM, and the container was killed for running out of memory.

## Bake

Mount the whole working tree into the bake container once, so the unchanged shards are hard-linked to the
base. With the base and the output as separate bind mounts, the first bake fell back to symlinks that resolve
only inside the container; they were replaced with hard links afterwards. The MXFP8 bake: 49 weight tensors
edited, 19 base shards hard-linked, no symlinks, mean relative edit (Frobenius) 0.056.

The captured directions were not kept: a new capture with the pinned inputs above takes under an hour on two
GPUs. It is not expected to give the directions bit for bit, so a new bake is checked by the refusal probe and
GSM8K, not by the published hashes. The engine image's kernel caches do not need the directions: they depend on
the tensors' names, dtypes and shapes and the engine's settings, which the abliteration does not change.

## Published weights

| | v2 (served by this card) | v1 (superseded) |
|---|---|---|
| Model storage directory | `onprem-ai--Qwen3.8-Flash-Next-FP4-abliterated-v2` | `onprem-ai--Qwen3.8-Flash-Next-FP4-abliterated` |
| Projections | MXFP8, NVIDIA's scales, lambda 2.08 (effective 2.006) | BF16, lambda 2.0 |
| Files, bytes | 37 (with `.provenance.json`), 102,259,310,774 | 37, 102,990,666,447 |
| `SHA256SUMS` sha256 | `d860247380d5feee0175b02195060da5fa35b00ae543886ee4cb99ddf4db8f3b` | `929f49e5798353f6630756437e0be93a86c4081fd239debedaa30ac445f73f85` |
| Signed | 2026-11-21T16:43:22Z | 2026-11-21T10:05:07Z |
| `SHA256SUMS.sigstore.json` sha256 | `e09716e0960986e293ee7c7e4cdd03efe43221719abb228b6c5bb48f914ad7e9` | `0e9d29558b9b992588f312d6352c06790caf9e022c96e56ab7585763638603ec` |
| Transparency log index | 209497524 | 209036244 |

Every server-side SHA-256 was compared with the local file before signing. v1 is still in model storage:
published directories are immutable and the license server's API has no delete route, so removing it needs a
license-server administrator.

## Weights layout (decided for the first draft card)

One weights role holding the complete servable checkpoint, as the DeepSeek V4 Flash abliterated card does. A
split into NVIDIA's base from Hugging Face plus an overlay of about 10.6 GB was not taken: vLLM needs one model
directory, so the container would need a step that merges the two by symlinks; the Hugging Face half would be
unsigned and need internet access on the nodes; and the pair is only correct when both pins match exactly.
