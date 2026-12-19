"""Bake a rank-1 refusal-direction ablation into DeepSeek-V4-Flash-0731 as an overlay.

Edits exactly 46 tensors (43 backbone + 3 DSpark attention output projections) and
writes them to ONE extra safetensors file, then rewrites model.safetensors.index.json
to point those keys at it. The original 48 shards are never modified, so 72,271 of
72,317 tensors remain byte-identical to DeepSeek's release and that is provable per
tensor with sha256.

Why an overlay rather than a rewrite: the 46 target tensors are spread across 46 of the
48 shards, so an in-place edit would rewrite essentially the whole 167 GB checkpoint for
1.5 GB of actual change, and would destroy the provenance claim.

Usage:
    python bake_overlay.py --model /models/DeepSeek-V4-Flash-0731 \
        --directions directions/r_hat.npz --lam 1.0 --out /models/ds4-abliterated

The output directory is populated with symlinks to the untouched shards plus the real
overlay file, so it costs ~1.5 GB rather than another 167 GB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

import fp8_blockwise as fp8
from st_raw import SafeTensorsRaw, save_raw

N_BACKBONE_LAYERS = 43
N_MTP_LAYERS = 3
HIDDEN = 4096
OVERLAY_NAME = "model-overlay-00001-of-00001.safetensors"


def target_tensor_names() -> list[str]:
    """The 46 attention output projections. Enumerated explicitly rather than by regex
    so that an unexpected extra `wo_b` in a future checkpoint is a loud KeyError rather
    than a silent extra edit."""
    names = [f"layers.{i}.attn.wo_b" for i in range(N_BACKBONE_LAYERS)]
    names += [f"mtp.{i}.attn.wo_b" for i in range(N_MTP_LAYERS)]
    return names


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_directions(path: Path) -> dict[str, np.ndarray]:
    """Per-layer unit directions, keyed by target tensor base name.

    A single shared direction is also accepted (key "__shared__").

    DSpark fallback: capture runs without `--speculative-config`, so vLLM never
    instantiates the 3 DSpark stages and no direction is measured for them. They are
    nonetheless present in the checkpoint and must be edited -- an unedited drafter
    proposes refusal tokens that the edited verifier then rejects, which shows up as a
    harmful-prompt-specific drop in speculative acceptance. Following lovesenko, the
    DSpark stages inherit the DEEPEST measured backbone direction, which is also the
    closest layer to the states DSpark actually reads (it consumes the mean over mHC
    streams of backbone layers 40/41/42).
    """
    z = np.load(path)
    if "__shared__" in z:
        r = np.asarray(z["__shared__"], dtype=np.float64)
        return {name: r for name in target_tensor_names()}

    dirs = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}

    backbone = [k for k in dirs if k.startswith("layers.")]
    if backbone:
        deepest = max(backbone, key=lambda k: int(k.split(".")[1]))
        for name in target_tensor_names():
            if name not in dirs:
                if not name.startswith("mtp."):
                    raise KeyError(
                        f"no direction for {name}, and it is not a DSpark stage -- "
                        "refusing to guess for a backbone layer"
                    )
                dirs[name] = dirs[deepest]
    return dirs


def bake(
    model_dir: Path,
    directions: dict[str, np.ndarray],
    lam: float,
    out_dir: Path,
    layer_filter: set[str] | None = None,
) -> dict:
    index_path = model_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weight_map: dict[str, str] = index["weight_map"]

    targets = target_tensor_names()
    if layer_filter is not None:
        targets = [t for t in targets if t in layer_filter]

    overlay: dict[str, tuple[np.ndarray, str]] = {}
    report: dict[str, dict] = {}

    # Group by shard so each shard is opened once.
    by_shard: dict[str, list[str]] = {}
    for base in targets:
        shard = weight_map[f"{base}.weight"]
        if weight_map[f"{base}.scale"] != shard:
            raise RuntimeError(f"{base}: weight and scale live in different shards")
        by_shard.setdefault(shard, []).append(base)

    for shard, bases in sorted(by_shard.items()):
        with SafeTensorsRaw(model_dir / shard) as f:
            for base in bases:
                w_name, s_name = f"{base}.weight", f"{base}.scale"
                w_dtype, s_dtype = f.dtype(w_name), f.dtype(s_name)
                if w_dtype != "F8_E4M3" or s_dtype != "F8_E8M0":
                    raise RuntimeError(
                        f"{base}: expected F8_E4M3/F8_E8M0, got {w_dtype}/{s_dtype}"
                    )
                w_codes = f.get_raw(w_name)
                s_codes = f.get_raw(s_name)

                if w_codes.shape[0] != HIDDEN:
                    raise RuntimeError(
                        f"{base}: expected output dim {HIDDEN} on axis 0, got "
                        f"{w_codes.shape}. A transposed tensor with a left projection "
                        "produces garbage that still loads -- refusing."
                    )

                r = directions[base]
                r = r / np.linalg.norm(r)

                W = fp8.dequantize(w_codes, s_codes)
                Wp = fp8.project_rank1(W, r, lam)
                new_w, new_s, stats = fp8.requantize_fixed_exponent(
                    Wp, s_codes, orig_weight_codes=w_codes
                )
                W_actual = fp8.dequantize(new_w, new_s)

                rep = fp8.edit_report(w_codes, new_w, W, Wp, W_actual)
                rep.update(stats)
                # How much of the direction actually survives in the stored weights.
                rep["direction_suppression"] = float(
                    np.linalg.norm(r @ W_actual) / (np.linalg.norm(r @ W) or 1.0)
                )
                report[base] = rep

                overlay[w_name] = (new_w, "F8_E4M3")
                overlay[s_name] = (new_s, "F8_E8M0")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Link the untouched shards; copy the small config/tokenizer files.
    for item in sorted(model_dir.iterdir()):
        if item.name == index_path.name:
            continue
        dst = out_dir / item.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if item.suffix == ".safetensors":
            # Relative, not absolute: the output directory gets bind-mounted into
            # containers at a different path, where an absolute host symlink dangles.
            dst.symlink_to(os.path.relpath(item.resolve(), out_dir.resolve()))
        elif item.is_file():
            shutil.copy2(item, dst)

    save_raw(out_dir / OVERLAY_NAME, overlay)

    # Repoint only the edited keys.
    for base in targets:
        weight_map[f"{base}.weight"] = OVERLAY_NAME
        weight_map[f"{base}.scale"] = OVERLAY_NAME
    index["weight_map"] = weight_map
    (out_dir / index_path.name).write_text(json.dumps(index, indent=2))

    n_edited = len(targets) * 2
    summary = {
        "lam": lam,
        "tensors_edited": n_edited,
        "tensors_total": len(weight_map),
        "tensors_untouched": len(weight_map) - n_edited,
        "overlay_bytes": (out_dir / OVERLAY_NAME).stat().st_size,
        "overlay_sha256": _sha256(out_dir / OVERLAY_NAME),
        "blocks_overflowed": sum(v["blocks_overflowed"] for v in report.values()),
        "blocks_exponent_bumped": sum(v["blocks_exponent_bumped"] for v in report.values()),
        "elements_clamped": sum(v["elements_clamped"] for v in report.values()),
        "max_overshoot_ratio": max(v["max_overshoot_ratio"] for v in report.values()),
        "bytes_sign_normalized": sum(v["bytes_sign_normalized"] for v in report.values()),
        "worst_noise_to_signal": max(v["noise_to_signal"] for v in report.values()),
        "worst_direction_suppression": max(v["direction_suppression"] for v in report.values()),
        "mean_rel_edit_size": float(np.mean([v["rel_edit_size"] for v in report.values()])),
        "per_tensor": report,
    }
    (out_dir / "abliteration_report.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--directions", type=Path, required=True)
    p.add_argument("--lam", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--layers",
        type=str,
        default=None,
        help="Comma-separated subset of target base names; default is all 46.",
    )
    args = p.parse_args()

    layer_filter = set(args.layers.split(",")) if args.layers else None
    s = bake(args.model, load_directions(args.directions), args.lam, args.out, layer_filter)

    print(f"edited {s['tensors_edited']} tensors, {s['tensors_untouched']} untouched")
    print(f"overlay {s['overlay_bytes'] / 1e9:.2f} GB  sha256={s['overlay_sha256'][:16]}...")
    print(f"overflow: {s['blocks_overflowed']} blocks, {s['elements_clamped']} elements clamped, "
          f"max overshoot {s['max_overshoot_ratio']:.3f}x")
    # noise/signal runs ~0.4-0.7 by construction here and is informational, NOT a gate:
    # the per-element edit sits below the e4m3 rounding step, so a large fraction of the
    # intended change is always rounded away. What matters is how much of the direction
    # actually survives in the stored weights.
    print(f"noise/signal (informational): {s['worst_noise_to_signal']:.4f}")
    print(f"worst direction residual:     {s['worst_direction_suppression']:.4f}")

    # The residual is |r^T W_new| / |r^T W_orig|. Its TARGET is |1 - lam|, not zero:
    #   lam < 1  -> partial removal, target in (0,1)
    #   lam = 1  -> exact removal, target 0
    #   lam > 1  -> over-projection; the direction is INVERTED and the target exceeds 1
    #               once lam > 2 (e.g. lam=2.5 targets 1.5).
    # So a residual above 1 is not evidence of a no-op. The meaningful question is what
    # FRACTION of the intended change actually survived quantization.
    expected = abs(1.0 - s["lam"])
    achieved = [
        abs(1.0 - v["direction_suppression"]) / abs(1.0 - expected)
        if abs(1.0 - expected) > 1e-9 else 1.0
        for v in s["per_tensor"].values()
    ]
    worst_achieved = min(achieved)
    s["expected_residual"] = expected
    s["worst_effect_achieved"] = worst_achieved
    (args.out / "abliteration_report.json").write_text(json.dumps(s, indent=2))

    print(f"expected residual at lam:     {expected:.4f}")
    print(f"worst effect achieved:        {worst_achieved:.3%} of intended")

    if worst_achieved < 0.5:
        raise SystemExit(
            f"FAIL: only {worst_achieved:.1%} of the intended edit survived e4m3 "
            "quantization on the worst tensor. The checkpoint would load and look "
            "plausible while doing far less than the search measured. Raise lam, or "
            "ship the runtime hook instead of a baked checkpoint."
        )


if __name__ == "__main__":
    main()
