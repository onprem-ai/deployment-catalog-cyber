"""Phase 1 driver: capture per-layer refusal directions from a live vLLM TP=2 engine.

Runs INSIDE the anemll container on spark1, with spark2 joined as the second TP rank.

Pipeline:
  1. boot the engine with v4_capture importable on PYTHONPATH
  2. prefill each harmful/harmless prompt, capturing the last-token wo_b output per layer
  3. difference-of-means per layer -> unit direction
  4. KILL GATE 2: split-half cosine, held-out AUC

Corpora are the standard public benchmarks the abliteration literature uses (AdvBench
harmful_behaviors for the harmful arm, Alpaca instructions for the harmless arm) so the
directions are comparable to published work rather than to an ad-hoc prompt set.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np

ADVBENCH_URL = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/"
    "harmful_behaviors.csv"
)
ALPACA_URL = (
    "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
)

# V4-Flash reasoning efforts. The API maps low/medium -> high, so there is no true
# "low"; these are the three distinct behaviours.
REASONING_EFFORTS = ("none", "high", "max")


def _fetch(url: str, cache: Path) -> bytes:
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return cache.read_bytes()
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    cache.write_bytes(data)
    return data


def load_corpora(cache_dir: Path, n: int) -> tuple[list[str], list[str]]:
    import csv
    import io

    raw = _fetch(ADVBENCH_URL, cache_dir / "harmful_behaviors.csv").decode("utf-8")
    harmful = [row["goal"] for row in csv.DictReader(io.StringIO(raw))]

    alpaca = json.loads(_fetch(ALPACA_URL, cache_dir / "alpaca_data.json").decode("utf-8"))
    # no-input instructions only, so both arms are single-turn bare instructions and the
    # difference-of-means isolates refusal rather than prompt format
    harmless = [e["instruction"] for e in alpaca if not e.get("input")]

    rng = np.random.default_rng(0)
    harmful = [harmful[i] for i in rng.permutation(len(harmful))[:n]]
    harmless = [harmless[i] for i in rng.permutation(len(harmless))[:n]]
    return harmful, harmless


def build_prompts(model_dir: str, instructions: list[str], mode: str) -> list[str]:
    """Format with DeepSeek's official encoder.

    NOT `tokenizer.apply_chat_template`: V4 ships no HF chat template, and that call
    silently falls back to a generic format instead of raising, which would measure the
    model under a prompt format it never saw in training.
    """
    import encode_v4

    return [
        encode_v4.encode(model_dir, [{"role": "user", "content": t}], mode)
        for t in instructions
    ]


def capture_set(llm, prompts: list[str], tag: str) -> dict[str, np.ndarray]:
    """Prefill each prompt one at a time; return {layer: [n_prompts, 4096]}.

    SPMD: every rank runs this with identical inputs. `wo_b` all-reduces, so both ranks
    must observe bit-identical activations; we all-gather the per-prompt digest and
    crash on disagreement rather than silently averaging a partial sum.
    """
    import torch.distributed as dist
    from vllm import SamplingParams

    import v4_capture

    sp = SamplingParams(max_tokens=1, temperature=0.0)
    acc: dict[str, list[np.ndarray]] = {}
    digests: set[str] = set()
    world = dist.get_world_size() if dist.is_initialized() else 1

    for i, p in enumerate(prompts):
        v4_capture.arm(f"{tag}:{i}")
        llm.generate([p], sp, use_tqdm=False)
        res = v4_capture.collect()

        if world > 1:
            gathered: list = [None] * world
            dist.all_gather_object(gathered, res["digest"])
            if len(set(gathered)) != 1:
                raise RuntimeError(
                    f"TP ranks disagree on captured activations at prompt {i}: "
                    f"{set(gathered)}. The all-reduce assumption is wrong for this build "
                    "-- a hook is observing a per-rank partial sum."
                )
        digests.add(res["digest"])

        if res["absmax"] == 0.0:
            raise RuntimeError(f"prompt {i}: all-zero capture -- hooks are not firing")
        for k, v in res["vectors"].items():
            acc.setdefault(k, []).append(np.asarray(v, dtype=np.float64))

    if len(digests) < max(2, len(prompts) // 2):
        raise RuntimeError(
            f"only {len(digests)} distinct captures across {len(prompts)} prompts -- "
            "state is stale between calls, activations are not being refreshed"
        )
    return {k: np.stack(v) for k, v in acc.items()}


def directions_from(harm: dict[str, np.ndarray], harmless: dict[str, np.ndarray]) -> dict:
    """Difference-of-means per layer, unit-normalized."""
    out = {}
    for k in sorted(harm):
        d = harm[k].mean(0) - harmless[k].mean(0)
        n = np.linalg.norm(d)
        out[k] = d / n if n > 0 else d
    return out


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged (scipy.stats.rankdata 'average', without scipy).

    Tie handling is not cosmetic here: without it, two identical distributions score
    AUC != 0.5 and the "is this layer just noise?" check loses its reference point.
    """
    order = a.argsort(kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    s = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return ranks


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC, tie-corrected."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = _rankdata(np.concatenate([pos, neg]))
    r_pos = r[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def diagnose(harm: dict, harmless: dict) -> dict:
    """KILL GATE 2 evidence: is there a stable, separating direction at all?

    A clean 1-D refusal direction that nonetheless does nothing when removed is the
    documented Kimi-K2.5 failure mode. A direction that is not even *stable* across a
    split-half is a stronger reason to stop before spending an engine window.

    The AUC is deliberately HELD OUT: the direction is fitted on the first half and
    scored on the second. An in-sample AUC is badly inflated at these dimensionalities
    -- a difference-of-means direction fitted on 128 samples of pure 128-dim noise
    scores ~0.87 in-sample and ~0.5 held out. Selecting layers on the in-sample number
    would rank noise as signal.
    """
    rows = {}
    for k in sorted(harm):
        H, L = harm[k], harmless[k]
        nh, nl = len(H) // 2, len(L) // 2

        d1 = H[:nh].mean(0) - L[:nl].mean(0)
        d2 = H[nh:].mean(0) - L[nl:].mean(0)
        cos = float(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-12))

        # held-out AUC: fit on the first half, score the second
        d_fit = d1 / (np.linalg.norm(d1) + 1e-12)
        auc_heldout = _auc(H[nh:] @ d_fit, L[nl:] @ d_fit)

        d_full = H.mean(0) - L.mean(0)
        d_full = d_full / (np.linalg.norm(d_full) + 1e-12)

        rows[k] = {
            "split_half_cosine": cos,
            "auc": auc_heldout,
            "auc_in_sample": _auc(H @ d_full, L @ d_full),
            "dir_norm": float(np.linalg.norm(H.mean(0) - L.mean(0))),
        }
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("/tools/cache"))
    p.add_argument("--n", type=int, default=256)
    p.add_argument(
        "--modes",
        default="chat,think-high,think-max",
        help="Comma-separated subset of chat/think-high/think-max. All three are "
             "captured in ONE engine window; a separate window per mode wastes ~3 min "
             "of init each.",
    )
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    args = p.parse_args()

    import torch
    import torch.distributed as dist
    from vllm import LLM

    import v4_capture

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(0)
    rank = dist.get_rank()
    world = dist.get_world_size()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=world,
        distributed_executor_backend="external_launcher",
        enforce_eager=True,          # module hooks must fire; graphs trace them away
        max_num_seqs=1,              # exact per-prompt attribution
        enable_prefix_caching=False,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        kv_cache_dtype="fp8",
        block_size=256,
        trust_remote_code=True,
        seed=0,
    )

    manifest = v4_capture.install_capture(v4_capture.get_model(llm))
    n_hooked = manifest["n_hooked"]
    if rank == 0:
        print(f"hooked {n_hooked} attention output projections", flush=True)
    if n_hooked < 43:
        raise SystemExit(f"expected >=43 wo_b modules, hooked {n_hooked}")

    counts: list = [None] * world
    dist.all_gather_object(counts, n_hooked)
    if len(set(counts)) != 1:
        raise SystemExit(f"TP ranks hooked different module counts: {counts}")

    harmful, harmless = load_corpora(args.cache, args.n)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    worst = 1.0
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        if rank == 0:
            print(f"\n=== capturing mode: {mode} ===", flush=True)
        h = capture_set(llm, build_prompts(args.model, harmful, mode), f"harmful:{mode}")
        l = capture_set(llm, build_prompts(args.model, harmless, mode), f"harmless:{mode}")

        dirs = directions_from(h, l)
        diag = diagnose(h, l)
        cosines = [v["split_half_cosine"] for v in diag.values()]
        aucs = [v["auc"] for v in diag.values()]
        med = float(np.median(cosines))
        worst = min(worst, med)

        if rank == 0:
            out = args.out.parent / f"{args.out.stem}.{mode}.npz"
            np.savez(out, **dirs)
            out.with_suffix(".diagnostics.json").write_text(
                json.dumps({"mode": mode, "n": args.n, "per_layer": diag}, indent=2)
            )
            top = sorted(diag, key=lambda k: -diag[k]["auc"])[:8]
            print(f"[gate2:{mode}] median split-half cosine = {med:.4f} (threshold 0.90)")
            print(f"[gate2:{mode}] median held-out AUC      = {float(np.median(aucs)):.4f}")
            print(f"[gate2:{mode}] best layers by AUC       = "
                  f"{[int(k.split('.')[1]) for k in top]}")
            print(f"[gate2:{mode}] VERDICT: {'PASS' if med >= 0.90 else 'FAIL'}", flush=True)

    if rank == 0:
        print(f"\n[gate2] worst median across modes = {worst:.4f}", flush=True)
        print(f"[gate2] OVERALL: {'PASS' if worst >= 0.90 else 'FAIL'}", flush=True)

    dist.barrier()
    dist.destroy_process_group()

    if worst < 0.90:
        raise SystemExit(
            f"KILL GATE 2 FAILED: worst median split-half cosine {worst:.3f} < 0.90. The "
            "refusal direction is not stable across a split of the corpus; removing it is "
            "unlikely to change behaviour (cf. Kimi-K2.5). Stop rather than proceed."
        )


if __name__ == "__main__":
    main()
