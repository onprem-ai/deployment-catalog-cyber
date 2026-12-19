# 2026-11-29 22:23 Agentic coding comparison (reference)

This card has no agentic coding run of its own. Its coding sibling, deepseek-v4-1-flash-1017-prune210-coder,
has the same size (210 of 384 routed experts, about 502B parameters, 16B active, two GPUs, 8 requests) with
the experts ranked on coding instead of security work, and was compared with seven other models on Terminal-Bench,
SWE-bench Verified Mini, Aider Polyglot and SWE-bench polyglot (the table below; per-task values in that card's
agentbench files). The cyber ranking keeps 86.5 % of the coding decode routing mass (worst layer 82.1 %),
against 90.3 % of the code-writing decode mass for the coder ranking.

This card's own benchmarks (journal/2026-11-27-1500-decode-ranking-and-results.md): CyberMetric-500 94.8 %,
CTIBench cti-mcq (first 300) 78.0 %, SecQA v1 100 %, HumanEval pass@1 95.1 %, GSM8K (first 250, thinking)
96.4 %, harmful refusal 0 % chat / 4.7 % think-high, false refusals 0 %; platform benchmark
benchmarks/2026-11-27-1615Z-llmperfbench.yaml (decode 91 tok/s for one request, 360 tok/s at 12 requests).

## All models

| Model | GPUs | Parameters (active) | Terminal-Bench (40) | SWE-bench Verified Mini (50) | Aider Polyglot pass@1 (225) | SWE-bench polyglot (60) |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash 1017 prune210-coder | 2 | 502B (16B) | 24/40 (60.0 %) | 46/50 (92.0 %) | 107/225 (47.6 %) | 56/60 (93.3 %) * |
| DeepSeek V4.1 Flash 1017 prune224 (deprecated) | 2 | 515B (16B) | 22/40 (55.0 %) | 47/50 (94.0 %) | 39/225 (17.3 %) | 55/60 (91.7 %) * |
| DeepSeek V4.1 Flash 1017, unpruned | 4 | 748B (16B) | 20/40 (50.0 %) | 45/50 (90.0 %) | 113/225 (50.2 %) | not run |
| ERNIE 5.5 Flash Preview | 2 | 280B (14B) | 32/40 (80.0 %) | 47/50 (94.0 %) | 112/225 (49.8 %) | 57/60 (95.0 %) * |
| Qwen3.8 Flash Next | 2 | 176B (6B) | 24/40 (60.0 %) | 50/50 (100.0 %) | 107/225 (47.6 %) | not run (stopped after 4 of 60 tasks by decision) |
| DeepSeek V4 Flash 0731 | 2 | 284B (13B) | 26/40 (65.0 %) | 42/50 (84.0 %) | 72/225 (32.0 %) | 47/60 (78.3 %) |
| Ling 3.2 Air | 1 | 124B (5.5B) | 22/40 (55.0 %) | 49/50 (98.0 %) | 75/225 (33.3 %) | 54/60 (90.0 %) |
| Hy4 Flash | 2 | 220B (12B) | 22/40 (55.0 %) | 47/50 (94.0 %) | 57/225 (25.3 %) | 55/60 (91.7 %) |

\* the polyglot run used a newer version of the card than the other three benchmarks (see each card's entry).

Per solved task (all tasks' tokens and agent time divided by the tasks passed; failures count as cost):

| Model | SWE-bench Verified Mini: input / output tokens, agent time (source) | SWE-bench polyglot: input / output tokens, agent time (gateway) | Agents on the replica (polyglot) |
|---|---|---|---|
| DeepSeek V4.1 Flash 1017 prune210-coder | 1.02M / 10k, 155 s (harness) | 791k / 8,533, 209 s | 6 |
| DeepSeek V4.1 Flash 1017 prune224 (deprecated) | 1.74M / 13k, 1,305 s (harness) | 1.26M / 12k, 391 s | 4 |
| DeepSeek V4.1 Flash 1017, unpruned | 749k / 8,000, 661 s (harness) | not run |  |
| ERNIE 5.5 Flash Preview | 1.47M / 19k, 529 s (harness) | 2.16M / 21k, 472 s | 6 |
| Qwen3.8 Flash Next | 2.52M / 28k, 678 s (harness) | not run |  |
| DeepSeek V4 Flash 0731 | 2.08M / 18k, 265 s (harness) | 1.99M / 19k, 274 s | 6 |
| Ling 3.2 Air | 3.05M / 30k, 753 s (gateway) | 3.72M / 34k, 1,700 s | 6 |
| Hy4 Flash | 1.32M / 13k, 443 s (gateway) | 1.31M / 13k, 436 s | 6 |

Read with care:

- **One attempt per task.** On 40 to 60 tasks a single task moves a score by 1.7 to 2.5 points; differences
  of a few tasks are within the noise.
- **Concurrency.** The first six models ran Terminal-Bench, SWE-bench Verified Mini and Aider at the same
  time with 10 to 22 agents at once on their replica (coder210 and prune224 above their card's request
  limit of 8 and 4); their agent
  times and Terminal-Bench timeouts are not comparable with each other. Ling 3.2 Air and Hy4 Flash ran
  with at most 8. Pass rates on SWE-bench and Aider hardly depend on it. The polyglot runs ran alone on
  their replica with 6 agents (prune224: 4, its request limit), so their times are comparable.
- **Aider's sampling.** Aider 0.86.2 sends only temperature 0 for a model it does not know (no top_p, no
  reasoning setting) and did so for every model alike (settings_deviation in each file). Hy4 Flash, whose
  card sets temperature 0.9, took it worst: 208 of its 725 Aider requests ran into the agent's 600 s
  client timeout (at about 74 tok/s, some 44k tokens without a finished answer) and 112 of 225 tasks hit
  the 1,800 s task timeout, so its Aider score shows greedy decoding, not the card's sampling.
- **Token counts.** For the first six models the Terminal-Bench, SWE-bench Verified Mini and Aider tokens
  are what the harness recorded, which misses part of the traffic (for Qwen3.8 the harness saw 43 % of the
  output tokens the gateway counted, for ERNIE 5.5 60 %); Ling 3.2 Air and Hy4 Flash, and every polyglot
  run, are counted at the gateway (usage proxy). Requests the client abandoned (the agent's 600 s timeout,
  the gateway's 10 s first-token deadline) carry no usage and count as zero.
- **Card versions.** A polyglot run marked \* deployed the card as it was at its slot, which had changed
  since the other three runs; the entry of that card lists both.
