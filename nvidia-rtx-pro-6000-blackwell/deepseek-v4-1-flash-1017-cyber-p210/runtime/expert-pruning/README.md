# Expert pruning for DeepSeek V4.1 Flash 1017: domain-ranked keep sets

Builds the keep sets of the two-GPU cards `deepseek-v4-1-flash-1017-cyber-p210` (this card) and
`deepseek-v4-1-flash-1017-prune210-coder` (onprem-ai/deployment-catalog, whose own copy of this tooling is
coder-only): 210 of 384 routed experts
per layer, chosen from the routing the unpruned model shows on a domain's traffic, with the experts it
reasons with protected. The cards' journals record the runs, the measurement design and the results; this
folder is the code.

## Method

1. **Count routing on the unpruned model.** `container-files/abl41.py` of the abliteration
   pipeline (`runtime/abliteration/` of the card `deepseek-v4-1-flash-1017-cyber` in this repository) with `ABL_ROUTING=1`, on a four-GPU card (the official
   1017 card, or the cyber card for the cyber variant): a hook on every target layer's router
   (`mlp.gate`) recomputes the text-token routing (sqrtsoftplus scores plus the correction bias, top 6,
   renormalized) and sums, per expert, the routed-token count and the gate-weight mass, separately for
   prompt tokens (eager prefill) and generated tokens (the decode CUDA graphs). The router is hooked
   because V4.1 routes through `vision_topk` and fused graph kernels, not through `TopK`.
2. **Profile cleanly.** For the decode counts the profiling card runs without speculative decoding (each
   generated token passes the main model once) and with a CUDA graph for every batch size up to
   `--max-running-requests` (`--cuda-graph-bs 1 ... 16`, so no padded rows are counted). Thinking on.
   Every rank routes the same tokens, so rank 0's file is the statistic.
3. **Rank with a reasoning floor.** `scripts/build_keep_set.py`: per layer a 0/1 program (HiGHS) keeps
   exactly 210 experts, maximizing the domain's prompt and decode mass (equal weight), with the reasoning
   decode mass (GSM8K train and MATH train) at least 95 % of the best any 210 experts carry. Without the
   floor both domain rankings dropped hundreds of the experts the model reasons with, and GSM8K fell from
   98 % to 49 % (coding) and 33 % (security); with it, 97.6 % and 96.4 %.
4. **Analyze.** `scripts/analyze_routing.py`: per keep set, the kept share of each corpus' prompt and
   decode mass, and per layer the "critical" experts (the fewest carrying 80 % of a corpus' mass) a keep
   set drops.

## Run order

In a work directory (`PRUNE_WORK_DIR`, default the current directory):

1. `scripts/fetch_sources.py` (needs `gh`): the public sources at pinned revisions, under `src/` and
   `eval/`. Place `coding/prompts.jsonl` from OnPrem AI model storage `onprem-ai--coding-prompts--v1`.
2. `scripts/build_corpora.py` (pandas, pyarrow): prompts only, seed 1 (coding-rank, coding-holdout,
   coding-security, cyber, reasoning, coding-gen, cyber-gen).
3. A profiling card: the official (or cyber) 1017 four-GPU card with `ABL_ROUTING=1` and
   `container-files/abl41.py`, without speculative decoding, `--max-running-requests 16`,
   `--cuda-graph-bs 1 ... 16`. Open an SSH tunnel to the replica's port.
4. `scripts/profile_routing.py SUITE CORPUS OUT` per corpus: prompt profile with `ABL_MAX_TOKENS=1`;
   generation profile with `ABL_MODE=think-high`, `ABL_MAX_TOKENS` 512-768, `ABL_CONCURRENCY=16`.
   Answers are never stored, only the per-expert sums.
5. `scripts/build_keep_set.py --keep 210 --stats DOMAIN-prompt=routing-X.pt#prompt:0.5
   --stats DOMAIN-decode=routing-X-gen.pt#decode:0.5 --stats reasoning=routing-reasoning.pt#decode:0
   --floor reasoning=0.95 --out keep210-X.json`.
6. `scripts/make_cards.py coder|cyber KEEP_SET MEM_FRACTION`: the card directory from the prune224 card
   (`PRUNE224_CARD_DIR`; for cyber also `ABL_CARD_DIR`, the cyber card). `container-files/sitecustomize.py`
   here applies the keep set and the abliteration overlay in one loader (two finders for the same modules
   would never both run).
7. `scripts/evals210.py humaneval|mcq|refusal|speed|needle LABEL` plus `evals.py gsm8k|tools` of the
   abliteration folder: scores only. The needle test sends every request unique from its first token, so
   no length passes on cached prefix (it reports `cached_tokens`). HumanEval runs the model's code in a
   Docker container without network.
8. `scripts/rss_sampler.sh` on the inference node: the engine's RSS and host memory every 2 s, for the
   context test.

Tests: `tests/test_routing.py` (the counter against a direct computation, CPU torch) and
`tests/test_keep_set.py` (the 0/1 program and the floor).

## Context limit

On two GPUs the engine dies (SIGKILL) above about 213k prompt tokens with fresh prompts: each GPU's
memory fills to its physical limit during the long prefill (working memory that scales with the
context; the KV pool is fixed at start), while host RAM stays at 15 GB RSS. The cards are set to 200k;
a smaller `--chunked-prefill-size` or a lower `--mem-fraction-static` would leave more headroom. Evidence
and numbers: the coder card's journal `2026-11-27-1415-context-limit.md`.
