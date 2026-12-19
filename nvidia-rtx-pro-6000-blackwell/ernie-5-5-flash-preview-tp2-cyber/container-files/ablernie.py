"""Refusal-direction work for ERNIE 5.5 Flash Preview on vLLM (onprem.ai).

Installed by sitecustomize.py in every process of the container (the API server and the
tensor-parallel workers). Each part is switched on by its own environment variable:

ABL_OVERLAY=<safetensors>
    The published edited tensors replace the checkpoint's by name while the model loads
    (the catalog card). The overlay holds the attention output projection
    (`self_attn.o_proj.weight`, F8_E4M3 4096 x 8192, and its `weight_scale_inv`, F32 32 x 64,
    one power-of-two scale per 128 x 128 block) of the 43 target layers and of the 3 DSpark
    drafter stages (`model.mtp.N`), with the checkpoint's names, dtypes and shapes. Each
    replaced tensor is checked against the checkpoint's dtype and shape, and the count
    against ABL_OVERLAY_EXPECT (86 for the target model, 6 for the drafter).
ABL_BAKE_DIRECTIONS=<npz> with ABL_BAKE_LAMBDA=<float>
    The same edit computed while the model loads, for testing before publishing:
    W <- W - lambda r (r^T W) on each o_proj (axis 0 is the output axis), re-quantized to
    F8_E4M3 with the checkpoint's own block scales. An element the edit does not move keeps
    its byte; a block's scale is doubled only where the edit overflows E4M3. Each tensor's
    SHA-256, raised-block count and effective lambda are logged. The drafter stages get
    r_draft.
ABL_RUNTIME=1
    Forward hooks on every `attn.wo_b` (vLLM's name for o_proj) of the target model and of
    the DSpark drafter, installed when the model runner has loaded the model, plus `/abl/*`
    routes on the API server. Run with --enforce-eager: compiled graphs do not call hooks.
    - capture: with a suite armed, each prefill forward (>= 8 tokens, one request at a time)
      records the last token's wo_b output per target layer. wo_b is a RowParallelLinear
      that all-reduces inside its forward at TP=2 (the fused DeepGEMM path is off unless
      TP=1), so every rank records the same vectors; the per-rank digests prove it.
    - ablation: y <- y - lambda r_l (r_l^T y) on every wo_b output; the drafter's stages use
      r_draft. Direction and lambda are GPU buffers, changed without a restart.
    Routes: POST /abl/control (JSON merged into the control file), POST /abl/directions (an
    .npz with r [43, 4096] and r_draft [4096]), GET /abl/status, GET /abl/file?name=...
"""
import json
import os
import re
import sys
import threading
import time
import traceback

WORK = os.environ.get("ABL_WORK", "/tmp/abl")
CONTROL = os.path.join(WORK, "control.json")
DIRECTIONS = os.path.join(WORK, "directions.npz")
MIN_PREFILL_TOKENS = 8
N_LAYERS = 43
N_DRAFT = 3
# vLLM module names: model.layers.N.attn.wo_b (target and drafter alike)
_MOD_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.attn\.wo_b$")
# checkpoint names: model.layers.N.self_attn.o_proj.weight[_scale_inv], model.mtp.N...
_CKPT = re.compile(r"^model\.(?P<kind>layers|mtp)\.(?P<idx>\d+)\.self_attn\.o_proj\.(?P<what>weight|weight_scale_inv)$")


def _log(msg):
    print("[ablernie] pid %d: %s" % (os.getpid(), msg), file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------
# runtime hooks (capture and ablation)
# ---------------------------------------------------------------------------------------
class _Runtime:
    def __init__(self):
        self.lock = threading.Lock()
        self.rank = None
        self.target = []   # (layer, module, r buffer)
        self.draft = []    # (module, r buffer)
        self.lam = {}      # device -> 0-dim float32 tensor
        self.suite = ""
        self.records = {}  # layer -> list of float16 vectors
        self.dirs_version = None
        self.lam_value = 0.0
        self.thread = None
        self.device = None
        self.errors = []
        self.featcap = ""  # capture name: the drafter's feature-projection inputs go to featcap/<name>.npy
        self.feats = []
        self.draft_recs = []
        self.n_fwd = 0
        self.feat_hooks = 0

    def rank_dir(self):
        d = os.path.join(WORK, "rank%s" % self.rank)
        os.makedirs(d, exist_ok=True)
        return d

    def lam_on(self, device):
        import torch
        t = self.lam.get(device)
        if t is None:
            t = torch.zeros((), dtype=torch.float32, device=device)
            self.lam[device] = t
        return t

    def attach(self, model, drafter):
        import torch
        if self.rank is None:
            try:
                from vllm.distributed import get_tensor_model_parallel_rank
                self.rank = get_tensor_model_parallel_rank()
            except Exception:
                self.rank = 0
        n = 0
        for name, mod in model.named_modules():
            m = _MOD_LAYER.search(name)
            if not m:
                continue
            p = next(mod.parameters(), None)
            device = p.device if p is not None else torch.device("cuda")
            hidden = getattr(mod, "output_size", None)
            r = torch.zeros((int(hidden),), dtype=torch.float32, device=device)
            if self.device is None and device.type == "cuda":
                self.device = device
            lam = self.lam_on(device)
            layer = None if drafter else int(m.group(1))
            if drafter:
                self.draft.append((mod, r))
            else:
                self.target.append((layer, mod, r))
            mod.register_forward_hook(self._make_hook(layer, r, lam))
            n += 1
        if drafter:
            for name, mod in model.named_modules():
                if name.endswith("main_proj"):
                    mod.register_forward_pre_hook(self._feat_hook)
                    self.feat_hooks += 1
            # the drafter's context rows (main_x by position) and its forward calls, for parity tests
            inner = getattr(model, "model", None)
            orig = getattr(inner, "precompute_and_store_context_kv", None)
            if orig is not None:
                def precompute(main_x, context_positions, *a, **k):
                    self._draft_rec("ctx", main_x, context_positions)
                    return orig(main_x, context_positions, *a, **k)
                inner.precompute_and_store_context_kv = precompute
                self.feat_hooks += 1
            model.register_forward_hook(self._draft_fwd_hook, with_kwargs=True)
            # the first calls' submodule inputs and outputs (parity bisection)
            for name, mod in model.named_modules():
                if re.search(r"layers\.\d+(\.[A-Za-z_]+){0,2}$", name):
                    mod.register_forward_hook(self._make_mod_hook(name), with_kwargs=True)
        _log("rank %s: hooked %d wo_b modules of the %s (%s)" % (self.rank, n, "drafter" if drafter else "target", type(model).__name__))
        want = N_DRAFT if drafter else N_LAYERS
        if n != want:
            self.errors.append("%s: hooked %d wo_b, expected %d" % ("drafter" if drafter else "target", n, want))
        if self.thread is None:
            self.thread = threading.Thread(target=self._control_loop, daemon=True)
            self.thread.start()

    def _make_hook(self, layer, r, lam):
        import torch

        def hook(_mod, _inputs, output):
            y = output[0] if isinstance(output, tuple) else output
            if layer is not None and self.suite and y.dim() == 2 and y.shape[0] >= MIN_PREFILL_TOKENS \
                    and not torch.cuda.is_current_stream_capturing():
                vec = y[-1].detach().to(torch.float16).cpu().numpy()
                with self.lock:
                    self.records.setdefault(layer, []).append(vec)
            yf = y.float()
            out = (yf - lam * (yf @ r).unsqueeze(-1) * r).to(y.dtype)
            if isinstance(output, tuple):
                return (out,) + tuple(output[1:])
            return out
        return hook

    def _feat_hook(self, _mod, inputs):
        import torch
        if self.featcap and self.rank == 0 and not torch.cuda.is_current_stream_capturing():
            x = inputs[0]
            with self.lock:
                self.feats.append(x.detach().reshape(-1, x.shape[-1]).to(torch.float16).cpu())

    def _draft_rec(self, kind, *tensors):
        import torch
        if self.featcap and self.rank == 0 and not torch.cuda.is_current_stream_capturing():
            with self.lock:
                self.draft_recs.append((kind,) + tuple(t.detach().float().cpu() for t in tensors))

    def _make_mod_hook(self, name):
        import torch

        def first(x):
            if isinstance(x, torch.Tensor):
                return x
            if isinstance(x, (tuple, list)):
                for y in x:
                    if isinstance(y, torch.Tensor):
                        return y
            return None

        def hook(_mod, args, kwargs, output):
            if self.featcap and self.rank == 0 and self.n_fwd < 3 and not torch.cuda.is_current_stream_capturing():
                ins = [t.detach().float().cpu() if isinstance(t, torch.Tensor) else None for t in args]
                outs = output if isinstance(output, (tuple, list)) else (output,)
                outs = [t.detach().float().cpu() if isinstance(t, torch.Tensor) else None for t in outs]
                with self.lock:
                    self.draft_recs.append(("mod", name, self.n_fwd, ins, outs))
        return hook

    def _draft_fwd_hook(self, _mod, args, kwargs, output):
        ids = kwargs.get("input_ids", args[0] if args else None)
        pos = kwargs.get("positions", args[1] if len(args) > 1 else None)
        if ids is not None and pos is not None:
            self._draft_rec("fwd", ids, pos, output[0] if isinstance(output, tuple) else output)
            if self.featcap:
                self.n_fwd += 1

    def _flush_feats(self, name):
        import numpy as np
        import torch
        with self.lock:
            feats, self.feats = self.feats, []
            recs, self.draft_recs = self.draft_recs, []
        if recs:
            import torch
            d = os.path.join(WORK, "featcap")
            os.makedirs(d, exist_ok=True)
            torch.save(recs, os.path.join(d, name + ".drafter.pt"))
            _log("rank %s: featcap %s: %d drafter records" % (self.rank, name, len(recs)))
        if not feats:
            return
        x = torch.cat(feats).numpy()
        d = os.path.join(WORK, "featcap")
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, name + ".partial.npy"), x)
        os.replace(os.path.join(d, name + ".partial.npy"), os.path.join(d, name + ".npy"))
        with open(os.path.join(d, name + ".json"), "w") as f:
            json.dump({"name": name, "rows": int(x.shape[0]), "calls": len(feats), "sizes": [int(t.shape[0]) for t in feats]}, f)
        _log("rank %s: featcap %s: %d rows from %d calls" % (self.rank, name, x.shape[0], len(feats)))

    def _flush(self, suite):
        import hashlib
        import numpy as np
        with self.lock:
            recs, self.records = self.records, {}
        if not recs:
            return
        layers = sorted(recs)
        counts = {l: len(recs[l]) for l in layers}
        if len(set(counts.values())) != 1:
            self.errors.append("suite %s: uneven counts %s" % (suite, counts))
        stacked = {"l%02d" % l: np.stack(recs[l]) for l in layers}
        h = hashlib.sha256()
        for k in sorted(stacked):
            h.update(k.encode())
            h.update(stacked[k].tobytes())
        path = os.path.join(self.rank_dir(), suite + ".npz")
        np.savez(path + ".partial.npz", **stacked)
        os.replace(path + ".partial.npz", path)
        meta = {"suite": suite, "n": counts[layers[0]], "layers": len(layers), "digest": h.hexdigest()}
        with open(os.path.join(self.rank_dir(), suite + ".json"), "w") as f:
            json.dump(meta, f)
        _log("rank %s: saved %s (%d forwards, digest %s)" % (self.rank, suite, meta["n"], meta["digest"][:16]))

    def _apply_directions(self, version):
        import numpy as np
        import torch
        d = np.load(DIRECTIONS)
        r = torch.from_numpy(d["r"].astype("float32"))
        rd = torch.from_numpy(d["r_draft"].astype("float32"))
        for layer, _m, buf in self.target:
            buf.copy_(r[layer].to(buf.device))
        for _m, buf in self.draft:
            buf.copy_(rd.to(buf.device))
        torch.cuda.synchronize(self.device)
        self.dirs_version = version
        _log("rank %s: directions version %s loaded" % (self.rank, version))

    def _apply_lam(self, value):
        import torch
        for t in self.lam.values():
            t.fill_(float(value))
        torch.cuda.synchronize(self.device)
        self.lam_value = float(value)
        _log("rank %s: lambda %s" % (self.rank, value))

    def _control_loop(self):
        import torch
        if self.device is not None:
            torch.cuda.set_device(self.device)  # never touch another rank's GPU
        last_mtime = None
        last_beat = 0.0
        while True:
            time.sleep(0.2)
            try:
                try:
                    st = os.stat(CONTROL)
                    mtime = st.st_mtime_ns
                except FileNotFoundError:
                    mtime = None
                if mtime is not None and mtime != last_mtime:
                    last_mtime = mtime
                    ctl = json.load(open(CONTROL))
                    suite = ctl.get("capture") or ""
                    if suite != self.suite:
                        old, self.suite = self.suite, ""
                        if old:
                            self._flush(old)
                        with self.lock:
                            self.records = {}
                        self.suite = suite
                    fc = ctl.get("featcap") or ""
                    if fc != self.featcap:
                        old, self.featcap = self.featcap, ""
                        if old:
                            self._flush_feats(old)
                        with self.lock:
                            self.feats = []
                        self.featcap = fc
                    if ctl.get("dirs_version") not in (None, self.dirs_version):
                        self._apply_directions(ctl["dirs_version"])
                    if float(ctl.get("lambda", 0.0)) != self.lam_value:
                        self._apply_lam(ctl.get("lambda", 0.0))
                elif time.time() - last_beat < 5:
                    continue
                last_beat = time.time()
                with self.lock:
                    pending = {l: len(v) for l, v in self.records.items()}
                with open(os.path.join(self.rank_dir(), "heartbeat.json"), "w") as f:
                    json.dump({"rank": self.rank, "suite": self.suite, "lambda": self.lam_value,
                               "dirs_version": self.dirs_version, "target_hooks": len(self.target),
                               "draft_hooks": len(self.draft), "feat_hooks": self.feat_hooks, "featcap": self.featcap,
                               "feat_pending": len(self.feats), "pending": max(pending.values()) if pending else 0,
                               "errors": self.errors[-20:], "time": time.time()}, f)
            except Exception as e:  # report, never kill serving
                self.errors.append("control: %s: %s" % (type(e).__name__, e))
                _log(traceback.format_exc())


RUNTIME = _Runtime()


def attach_runner(runner):
    """Called after a GPU model runner loaded its model: hook the target and the drafter."""
    import torch.nn as nn
    if getattr(runner, "_ablernie_attached", False):
        return
    runner._ablernie_attached = True
    RUNTIME.attach(runner.model, drafter=False)
    # vLLM's V2 runner keeps the DSpark draft model on runner.speculator, the V1 runner on runner.drafter
    drafter = getattr(runner, "speculator", None) or getattr(runner, "drafter", None)
    model = getattr(drafter, "model", None) if drafter is not None else None
    if isinstance(model, nn.Module):
        RUNTIME.attach(model, drafter=True)
    else:
        RUNTIME.errors.append("no drafter model found on %s" % type(runner).__name__)
        _log("no drafter model found (drafter %r)" % type(drafter).__name__)


def add_routes(app):
    """Add the /abl routes to vLLM's FastAPI app (API server process)."""
    from fastapi import Request
    from fastapi.responses import FileResponse, JSONResponse

    os.makedirs(WORK, exist_ok=True)

    async def control(request: Request):
        body = await request.json()
        ctl = {}
        if os.path.exists(CONTROL):
            ctl = json.load(open(CONTROL))
        ctl.update(body)
        tmp = CONTROL + ".tmp"
        with open(tmp, "w") as f:
            json.dump(ctl, f)
        os.replace(tmp, CONTROL)
        return JSONResponse(ctl)

    async def directions(request: Request):
        data = await request.body()
        tmp = DIRECTIONS + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, DIRECTIONS)
        return JSONResponse({"bytes": len(data)})

    async def status():
        out = {"control": json.load(open(CONTROL)) if os.path.exists(CONTROL) else {}, "ranks": {}, "files": []}
        for root, _d, files in os.walk(WORK):
            for fn in files:
                p = os.path.join(root, fn)
                rel = os.path.relpath(p, WORK)
                if fn == "heartbeat.json":
                    try:
                        out["ranks"][rel.split("/")[0]] = json.load(open(p))
                    except Exception:
                        pass
                else:
                    out["files"].append([rel, os.path.getsize(p)])
        return JSONResponse(out)

    async def file(name: str):
        p = os.path.realpath(os.path.join(WORK, name))
        if not p.startswith(os.path.realpath(WORK) + "/") or not os.path.isfile(p):
            return JSONResponse({"error": "no such file"}, status_code=404)
        return FileResponse(p)

    app.add_api_route("/abl/control", control, methods=["POST"])
    app.add_api_route("/abl/directions", directions, methods=["POST"])
    app.add_api_route("/abl/status", status, methods=["GET"])
    app.add_api_route("/abl/file", file, methods=["GET"])
    _log("routes /abl/* added")


# ---------------------------------------------------------------------------------------
# load-time weight edit
# ---------------------------------------------------------------------------------------
E4M3_MAX = 448.0
BLOCK = 128


def _scale_values(scale):
    """Block scales as float64 multipliers, from F32 (ERNIE) or raw E8M0 codes."""
    import torch
    if scale.dtype == torch.uint8:
        return torch.pow(2.0, scale.double() - 127.0)
    return scale.double()


def _scale_out(s, like):
    import torch
    if like.dtype == torch.uint8:
        out = (torch.log2(s) + 127.0).round().to(torch.uint8)
        back = torch.pow(2.0, out.double() - 127.0)
    else:
        out = s.to(like.dtype)
        back = out.double()
    if not torch.equal(back, s):
        raise ValueError("block scale not representable in %s" % like.dtype)
    return out


def edit_o_proj(weight, scale, r, lam, block=BLOCK):
    """Return (new fp8 weight, new scale, raised blocks, effective lambda)."""
    import torch
    w8 = weight.cpu()
    s0 = _scale_values(scale.cpu())
    s = s0.clone()

    def expand(x):
        return x.repeat_interleave(block, 0).repeat_interleave(block, 1)[: w8.shape[0], : w8.shape[1]]
    S_orig = expand(s0)
    W = w8.double() * S_orig
    rr = r.double()
    rW = rr @ W                                   # [in]
    W2 = W - lam * torch.outer(rr, rW)
    q = W2 / S_orig
    o, i = q.shape
    blockmax = q.abs().reshape(o // block, block, i // block, block).amax(dim=(1, 3))
    over = blockmax > E4M3_MAX
    raised = int(over.sum())
    S = S_orig
    if raised:
        k = torch.ceil(torch.log2(blockmax[over] / E4M3_MAX))
        s[over] = s[over] * torch.pow(2.0, k)
        S = expand(s)
        q = W2 / S
    w_new = q.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    # an element whose value did not move keeps its original byte (this also keeps -0.0)
    same = w_new.double() == w8.double() * (S_orig / S)
    w_new = torch.where(same, w8.view(torch.uint8), w_new.view(torch.uint8)).view(torch.float8_e4m3fn)
    s_out = _scale_out(s, scale)
    Wq = w_new.double() * S
    eff = 1.0 - float((rr @ Wq) @ rW) / float(rW @ rW)
    return w_new.contiguous(), s_out.contiguous(), raised, eff


def load_directions(path):
    import base64
    import io
    import numpy as np
    import torch
    raw = open(path, "rb").read()
    if raw[:2] != b"PK":                          # base64 text of the .npz (catalog files are text)
        raw = base64.b64decode(raw)
    d = np.load(io.BytesIO(raw))
    return torch.from_numpy(d["r"].astype("float64")), torch.from_numpy(d["r_draft"].astype("float64"))


def tensor_sha256(t):
    import hashlib
    import torch
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def bake_weights(weights, kind):
    """Rewrite the (name, tensor) stream: edit each o_proj of `kind` (layers or mtp) with its scale."""
    r, rd = load_directions(os.environ["ABL_BAKE_DIRECTIONS"])
    lam = float(os.environ["ABL_BAKE_LAMBDA"])
    pending = {}
    done = 0
    for name, tensor in weights:
        m = _CKPT.match(name)
        if not m or m["kind"] != kind:
            yield name, tensor
            continue
        key = (m["kind"], m["idx"])
        pending.setdefault(key, {})[m["what"]] = (name, tensor)
        if len(pending[key]) < 2:
            continue
        parts = pending.pop(key)
        direction = rd if kind == "mtp" else r[int(m["idx"])]
        (wn, w), (sn, s) = parts["weight"], parts["weight_scale_inv"]
        t0 = time.time()
        w2, s2, raised, eff = edit_o_proj(w, s, direction, lam)
        _log("bake %s.%s: lambda %.3f -> effective %.4f, %d of %d blocks raised, %.1fs, weight sha256 %s, scale sha256 %s"
             % (kind, m["idx"], lam, eff, raised, s.numel(), time.time() - t0, tensor_sha256(w2), tensor_sha256(s2)))
        done += 1
        yield wn, w2.to(w.device)
        yield sn, s2.to(s.device)
    if pending:
        raise ValueError("o_proj without its weight or scale: %s" % sorted(pending))
    _log("bake: edited %d %s projections" % (done, kind))


# ---------------------------------------------------------------------------------------
# overlay weights: the published edited tensors replace the checkpoint's by name
# ---------------------------------------------------------------------------------------
def read_safetensors(path):
    import struct
    import torch
    dt = {"F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": getattr(torch, "float8_e8m0fnu", None),
          "BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = bytearray(f.read())
    out = {}
    for name, m in header.items():
        if name == "__metadata__":
            continue
        a, b = m["data_offsets"]
        out[name] = torch.frombuffer(data, dtype=torch.uint8, offset=a, count=b - a).view(dt[m["dtype"]]).reshape(m["shape"])
    return out


_OVERLAY = {}


def overlay_weights(weights, kind):
    """Rewrite the (name, tensor) stream: each `kind` tensor the overlay holds comes from it."""
    path = os.environ["ABL_OVERLAY"]
    if path not in _OVERLAY:
        _OVERLAY[path] = read_safetensors(path)
    overlay = _OVERLAY[path]
    seen = set()
    for name, tensor in weights:
        if name in overlay and name.startswith("model.%s." % kind):
            new = overlay[name]
            if tuple(new.shape) != tuple(tensor.shape) or new.dtype != tensor.dtype:
                raise ValueError("overlay %s: %s %s, checkpoint %s %s" % (name, new.dtype, tuple(new.shape), tensor.dtype, tuple(tensor.shape)))
            seen.add(name)
            yield name, new.to(tensor.device)
            continue
        yield name, tensor
    _log("overlay: replaced %d %s tensors from %s" % (len(seen), kind, path))
    want = os.environ.get("ABL_OVERLAY_EXPECT_" + kind.upper())
    if want is not None and len(seen) != int(want):
        raise ValueError("overlay: replaced %d %s tensors, expected %s" % (len(seen), kind, want))
