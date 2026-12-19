"""Refusal-direction work for Qwen4 35B-A3B (RadixArk NVFP4) on SGLang (onprem.ai).

Installed by sitecustomize.py in every process of the container (the HTTP server and the
scheduler that runs the model). Each part is switched on by its own environment variable:

ABL_OVERLAY=<safetensors>
    The published edited tensors replace the checkpoint's by name while the model loads (the
    catalog card): the attention output projections, BF16 2048 x 4096, of the 40 layers (30
    `linear_attn.out_proj`, 10 `self_attn.o_proj`) and of the MTP layer (`mtp.layers.0.self_attn.o_proj`).
    Each replaced tensor is checked against the checkpoint's dtype and shape, and the count
    against ABL_OVERLAY_EXPECT_TARGET (40) and ABL_OVERLAY_EXPECT_MTP (1).
ABL_BAKE_DIRECTIONS=<npz, raw or base64> with ABL_BAKE_LAMBDA=<float>
    The same edit computed while the model loads, for testing before publishing:
    W <- W - lambda r (r^T W) on each projection (axis 0 is the output axis), in float64,
    rounded to BF16. Each tensor's SHA-256 and effective lambda are logged. The MTP layer
    gets r_draft.
ABL_RUNTIME=1
    Forward hooks on every attention output projection of the target model and of the MTP
    model, installed when each has loaded its weights, plus `/abl/*` routes on the HTTP
    server. The hooks are GPU ops on in-place buffers, so CUDA graphs keep working.
    - capture: with a suite armed, each prefill forward (>= 8 tokens, outside graph capture)
      records the last token's projection output per target layer (one request at a time).
    - ablation: y <- y - lambda r_l (r_l^T y); the MTP layer uses r_draft.
    Routes: POST /abl/control (JSON merged into the control file), POST /abl/directions (an
    .npz with r [40, 2048] and r_draft [2048]), GET /abl/status, GET /abl/file?name=...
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
N_LAYERS = 40
N_DRAFT = 1
# SGLang module names: layers.N.linear_attn.out_proj (Gated DeltaNet layers) and layers.N.o_proj
# (the full-attention decoder layer holds its o_proj itself; the MTP layer is one of those)
_MOD_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:linear_attn\.out_proj|self_attn\.o_proj|o_proj)$")
# checkpoint names
_CKPT = re.compile(r"^(?P<kind>model\.language_model|mtp)\.layers\.(?P<idx>\d+)\.(?:linear_attn\.out_proj|self_attn\.o_proj)\.weight$")
KINDS = {"target": "model.language_model", "mtp": "mtp"}


def _log(msg):
    print("[ablqwen4] pid %d: %s" % (os.getpid(), msg), file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------
# runtime hooks (capture and ablation)
# ---------------------------------------------------------------------------------------
class _Runtime:
    def __init__(self):
        self.lock = threading.Lock()
        self.rank = None
        self.target = []   # (layer, module, r buffer)
        self.draft = []    # (module, r buffer)
        self.lam = {}
        self.suite = ""
        self.records = {}
        self.dirs_version = None
        self.lam_value = 0.0
        self.thread = None
        self.device = None
        self.errors = []
        self.calls = 0        # hook calls outside graph capture (diagnostics)
        self.last_shape = None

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
                from sglang.srt.distributed import get_tensor_model_parallel_rank
                self.rank = get_tensor_model_parallel_rank()
            except Exception:
                self.rank = 0
        n = 0
        for name, mod in model.named_modules():
            m = _MOD_LAYER.search(name)
            if not m or ".visual." in name:
                continue
            p = next(mod.parameters(), None)
            device = p.device if p is not None else torch.device("cuda")
            hidden = getattr(mod, "output_size", None) or p.shape[0]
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
        _log("rank %s: hooked %d projections of the %s (%s)" % (self.rank, n, "MTP model" if drafter else "target", type(model).__name__))
        want = N_DRAFT if drafter else N_LAYERS
        if n != want:
            self.errors.append("%s: hooked %d projections, expected %d" % ("mtp" if drafter else "target", n, want))
        if self.thread is None:
            self.thread = threading.Thread(target=self._control_loop, daemon=True)
            self.thread.start()

    def _make_hook(self, layer, r, lam):
        import torch

        def hook(_mod, _inputs, output):
            y = output[0] if isinstance(output, tuple) else output
            if layer == 0 and not torch.cuda.is_current_stream_capturing():
                self.calls += 1
                self.last_shape = list(y.shape)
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
            torch.cuda.set_device(self.device)
        last_mtime = None
        last_beat = 0.0
        while True:
            time.sleep(0.2)
            try:
                try:
                    mtime = os.stat(CONTROL).st_mtime_ns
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
                               "draft_hooks": len(self.draft), "calls": self.calls, "last_shape": self.last_shape, "pending": max(pending.values()) if pending else 0,
                               "errors": self.errors[-20:], "time": time.time()}, f)
            except Exception as e:  # report, never kill serving
                self.errors.append("control: %s: %s" % (type(e).__name__, e))
                _log(traceback.format_exc())


RUNTIME = _Runtime()


def add_routes(module):
    """Add the /abl routes to SGLang's FastAPI app (sglang.srt.entrypoints.http_server.app)."""
    from fastapi import Request
    from fastapi.responses import FileResponse, JSONResponse
    app = module.app
    os.makedirs(WORK, exist_ok=True)

    async def control(request: Request):
        body = await request.json()
        ctl = json.load(open(CONTROL)) if os.path.exists(CONTROL) else {}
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

    # before SGLang's own routes, so no catch-all can shadow them
    for path, fn, methods in (("/abl/control", control, ["POST"]), ("/abl/directions", directions, ["POST"]),
                              ("/abl/status", status, ["GET"]), ("/abl/file", file, ["GET"])):
        app.add_api_route(path, fn, methods=methods)
        app.router.routes.insert(0, app.router.routes.pop())
    _log("routes /abl/* added")


# ---------------------------------------------------------------------------------------
# load-time weight edit (BF16: no block scales, the edit is rounded once)
# ---------------------------------------------------------------------------------------
def edit_proj(weight, r, lam):
    """Return (new weight in the checkpoint's dtype, effective lambda)."""
    import torch
    W = weight.cpu().double()
    rr = r.double()
    rW = rr @ W
    w_new = (W - lam * torch.outer(rr, rW)).to(weight.dtype)
    eff = 1.0 - float((rr @ w_new.double()) @ rW) / float(rW @ rW)
    return w_new.contiguous(), eff


def load_directions(path):
    import base64
    import io
    import numpy as np
    import torch
    raw = open(path, "rb").read()
    if raw[:2] != b"PK":
        raw = base64.b64decode(raw)
    d = np.load(io.BytesIO(raw))
    return torch.from_numpy(d["r"].astype("float64")), torch.from_numpy(d["r_draft"].astype("float64"))


def tensor_sha256(t):
    import hashlib
    import torch
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def bake_weights(weights, kind):
    r, rd = load_directions(os.environ["ABL_BAKE_DIRECTIONS"])
    lam = float(os.environ["ABL_BAKE_LAMBDA"])
    done = 0
    for name, tensor in weights:
        m = _CKPT.match(name)
        if not m or m["kind"] != KINDS[kind]:
            yield name, tensor
            continue
        direction = rd if kind == "mtp" else r[int(m["idx"])]
        w2, eff = edit_proj(tensor, direction, lam)
        _log("bake %s: lambda %.3f -> effective %.4f, sha256 %s" % (name, lam, eff, tensor_sha256(w2)))
        done += 1
        yield name, w2.to(tensor.device)
    _log("bake: edited %d %s projections" % (done, kind))


def read_safetensors(path):
    import struct
    import torch
    dt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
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
    path = os.environ["ABL_OVERLAY"]
    if path not in _OVERLAY:
        _OVERLAY[path] = read_safetensors(path)
    overlay = _OVERLAY[path]
    prefix = KINDS[kind] + "."
    seen = set()
    for name, tensor in weights:
        if name in overlay and name.startswith(prefix):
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
