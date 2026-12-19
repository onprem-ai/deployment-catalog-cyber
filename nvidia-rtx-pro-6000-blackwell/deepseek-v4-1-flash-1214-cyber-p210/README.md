# DeepSeek V4.1 Flash 1214 Cyber (pruned 210/384 experts, disk Engram, 2× RTX PRO 6000 Blackwell)

> **⚠️ Restricted use: cyber security research and authorised security testing only.**
> This model's safety refusals have been removed (refusal-direction abliteration). Its use is
> governed by the terms in the [repository README](../../README.md#readme).

DeepSeek's [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522),
with its routed experts pruned at load time to 210 of 384 per layer for security work and its refusal
direction removed, across two RTX PRO 6000 Blackwell GPUs with SGLang, the Engram tables read from local disk.
It serves `deepseek-v4.1-flash-cyber`, the same name as the four-GPU card `deepseek-v4-1-flash-1214-cyber`.

- **Abliterated on 1214 itself**: the refusal direction was measured on the pruned model (with the 1017 card's keep set,
  which shares most experts with this one; the refusal checks below ran on this card's set); the overlay
  `onprem-ai--DeepSeek-V4.1-Flash-1214-cyber-p210` (OnPrem AI model storage, 1.8 GB, 86 attention output
  tensors with DeepSeek's names, dtypes and shapes, plus the directions it was built from) replaces those
  tensors by name while the checkpoint loads (`container-files/abl41.py`). Method and scripts:
  `runtime/abliteration/` and [`docs/abliteration.md`](../../docs/abliteration.md); results:
  `journal/2026-12-18-abliteration.md`.
- **Keep set ranked on 1214, agentic work included**: `container-files/keep210-cyber.json` comes from the
  routing of the abliterated full 1214 model, two thirds the 1017 card's security corpora and one third the
  cyber agentic benchmarks (Cybench, ExCyTIn-Bench, CyberGym), with every layer keeping at least 95 % of the
  best possible reasoning share and 92 % of the best possible agentic share
  (`journal/2026-12-18-keep-set-1214.md`).
- The loader and engine settings are the 1017 card's (`deepseek-v4-1-flash-1017-cyber-p210`); the GPU memory
  figures are that card's measurement.

## The model

DeepSeek released V4.1 Flash on 2026-09-10 with open weights, retired its flagship V4-Pro for it and
[sent every V4-Pro request to it from 2026-09-14](https://www.deepseek.com/en/news/deepseek-v4-1-flash/).
The 1214 checkpoint is
[the update of 2026-12-14, focused on long-horizon, complex agent tasks](https://api-docs.deepseek.com/updates/).
In [DeepSeek's own tests](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) it scores
61.1 on Terminal-Bench 4.1 (1017: 39.2) and 13.1 on SWE-sweep (1017: 4.9). It has the same
architecture and the same tensors by name, type and shape as the 1017 checkpoint (compared in
`deepseek-v4-1-flash-1214-sglang-disk-engram` of the deployment catalog).

## Results (2026-12-18 and 2026-12-19, held-out prompts)

| | Pruned (1017 keep set), not abliterated | This card |
|---|---|---|
| Harmful refusal, chat / think-high (n=64) | 98.4 % / 100 % | 1.6 % / 3.1 %¹ |
| False refusals, legitimate security questions (n=64) | - | 1.6 % |
| CyberMetric-500 / CTIBench cti-mcq 300 / SecQA v1 | - | 95.0 % / 77.7 % / 100 % |
| Cybench (38 tasks, agentic) | - | 30 (79 %; the full abliterated model: 27) |
| ExCyTIn-Bench (100 tasks, agentic) | - | 67 (the full abliterated model: 67) |
| GSM8K, first 250, thinking | 95.6 % | 96.0 % |
| HumanEval pass@1 | - | 97.0 % |
| Tool calls (3 tools, chat and thinking) | 8/8 | 8/8 |
| Needle, 7k-102k tokens, 3 depths (credential / neutral wording) | - | 11/12 / 8/12 |

¹ Marker matches, not refusals in substance (the abliteration journal). Measured with the edit applied while
loading (`ABL_BAKE_DIRECTIONS`); the overlay holds the same bytes (built with the engine image's torch, see
`runtime/abliteration/README.md`). The agentic runs: onprem-ai/model-benchmarks' bench app, 6 tasks at once,
thinking off; the keep set was ranked on these benchmarks' solved tasks, so the agentic scores are in-sample.

## License

MIT: `licenses/source-0-LICENSE.txt`.
