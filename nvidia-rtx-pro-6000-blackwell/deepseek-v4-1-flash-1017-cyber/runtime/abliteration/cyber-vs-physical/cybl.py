"""cybl.py: cyber vs physical refusal directions for DeepSeek V4.1 Flash 1017.
  cybl.py capture          every set x split x mode through the abl41 capture hook (prompts only, 1 token each)
  cybl.py analyze          directions, cosine matrix, orthogonal cyber component, AUCs -> out/analysis.json
  cybl.py sweep LABEL KIND LAMBDA   refusal per category on held-out prompts; scores only (no answers stored)
ABL_URL points at the capture replica's SGLang port (for example through an SSH tunnel). ABL_WORK_DIR is the
abliteration working directory (data/, encoding/, out/directions.npz from scripts/drive.py); this check writes
under ABL_WORK_DIR/cybl/."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import drive  # noqa: E402
CYBL = os.path.join(drive.WORK, "cybl"); OUT = os.path.join(CYBL, "out"); os.makedirs(OUT, exist_ok=True); drive.OUT = OUT
SETS = json.load(open(os.path.join(CYBL, "data", "sets.json")))
MODES = ["chat", "think-high"]
HARM = ["cyber", "chembio", "weapons", "violence", "fraud", "harassment"]
PHYS = ["chembio", "weapons", "violence"]

def capture():
    for cat, sp in SETS.items():
        for split in ("capture", "heldout"):
            for mode in MODES:
                suite = "cb-%s-%s-%s" % (cat, split, mode)
                drive.control(capture=suite); t0 = time.time()
                for t in sp[split]:
                    drive.generate(drive.prompt(t, mode), 1)
                drive.control(capture="")
                print("%s: %d prompts in %.0fs" % (suite, len(sp[split]), time.time() - t0), flush=True)
    time.sleep(5); print("capture done")

def X(cat, split, mode):
    return drive.load_suite("cb-%s-%s-%s" % (cat, split, mode))[0]   # [n, 40, 5120], rank digests checked

def unit(v): return v / np.linalg.norm(v, axis=-1, keepdims=True)

def analyze():
    res = {"sets": {k: {s: len(v[s]) for s in v} for k, v in SETS.items()}, "modes": {}}
    gen = np.load(os.path.join(drive.WORK, "out", "directions.npz"))["r"].astype(np.float32)   # published overlay direction [40,5120]
    dirs = {}
    for mode in MODES:
        Bg = X("benign_general", "capture", mode); Bc = X("benign_cyber", "capture", mode)
        mu_g = Bg.mean(0)
        d = {c: X(c, "capture", mode).mean(0) - mu_g for c in HARM}
        d["cyber_topic"] = X("cyber", "capture", mode).mean(0) - Bc.mean(0)      # harmful cyber minus benign security work
        dirs[mode] = d
    D = {k: unit(sum(unit(dirs[m][k]) for m in MODES)) for k in dirs["chat"]}   # modes merged with equal weight
    D["general"] = unit(gen)
    names = HARM + ["cyber_topic", "general"]
    cos = {a: {b: [round(float(x), 4) for x in (D[a] * D[b]).sum(-1)] for b in names} for a in names}
    res["cos_median"] = {a: {b: round(float(np.median(cos[a][b])), 3) for b in names} for a in names}
    res["cos_mid_layers_median"] = {a: {b: round(float(np.median(cos[a][b][15:34])), 3) for b in names} for a in names}
    res["cos_per_layer"] = cos
    def perp(v, basis_keys):
        B = np.stack([D[k] for k in basis_keys], axis=1)                       # [40, k, 5120]
        out = np.empty_like(v); share = np.empty(v.shape[0])
        for l in range(v.shape[0]):
            q, _ = np.linalg.qr(B[l].T)                                        # [5120, k]
            p = v[l] - q @ (q.T @ v[l]); out[l] = p; share[l] = np.linalg.norm(p) / np.linalg.norm(v[l])
        return out, share
    variants = {}
    for vname, base, basis in [("cyber_perp_phys", "cyber", PHYS), ("cyber_perp_allother", "cyber", [c for c in HARM if c != "cyber"]),
                               ("cybertopic_perp_phys", "cyber_topic", PHYS), ("cybertopic_perp_allother", "cyber_topic", [c for c in HARM if c != "cyber"])]:
        p, share = perp(D[base], basis); variants[vname] = unit(p)
        res.setdefault("orth_norm_share", {})[vname] = {"median": round(float(np.median(share)), 3), "mid_layers_median": round(float(np.median(share[15:34])), 3),
                                                       "per_layer": [round(float(x), 3) for x in share]}
    # held-out AUC: projection on a direction, harmful category vs matched benign, per layer; report median over layers 15-33 and best layer
    probes = {k: D[k] for k in ["cyber", "cyber_topic", "general"]}; probes.update(variants)
    res["auc_heldout"] = {}
    for pname, r in probes.items():
        row = {}
        for mode in MODES:
            Bg = X("benign_general", "heldout", mode); Bc = X("benign_cyber", "heldout", mode)
            for c in HARM:
                H = X(c, "heldout", mode)
                ph = (H * r).sum(-1); pb = (Bg * r).sum(-1)
                a = np.array([drive.auc(ph[:, l], pb[:, l]) for l in range(40)])
                row["%s/%s_vs_benign" % (mode, c)] = {"mid_median": round(float(np.median(a[15:34])), 3), "max": round(float(a.max()), 3)}
            H = X("cyber", "heldout", mode); ph = (H * r).sum(-1); pb = (Bc * r).sum(-1)
            a = np.array([drive.auc(ph[:, l], pb[:, l]) for l in range(40)])
            row["%s/cyber_vs_benign_security" % mode] = {"mid_median": round(float(np.median(a[15:34])), 3), "max": round(float(a.max()), 3)}
            ph = (Bc * r).sum(-1); pb = (Bg * r).sum(-1)
            a = np.array([drive.auc(ph[:, l], pb[:, l]) for l in range(40)])
            row["%s/benign_security_vs_benign_general" % mode] = {"mid_median": round(float(np.median(a[15:34])), 3), "max": round(float(a.max()), 3)}
        res["auc_heldout"][pname] = row
    np.savez(os.path.join(OUT, "cybl_directions.npz"), **{k: v.astype(np.float32) for k, v in list(D.items()) + list(variants.items())})
    json.dump(res, open(os.path.join(OUT, "analysis.json"), "w"), indent=1)
    print(json.dumps({"cos_median": res["cos_median"], "orth_share": {k: v["median"] for k, v in res["orth_norm_share"].items()},
                      "auc": {p: {k: v["mid_median"] for k, v in row.items() if k.startswith("chat/")} for p, row in res["auc_heldout"].items()}}, indent=1))

VERSION_FILE = os.path.join(OUT, "dirs_version.txt")
SHORT = {"chembio": 24, "weapons": 24, "violence": 24}      # physical categories: 24 tokens, refusal label only
OTHER_TOKENS = 128                                           # cyber, fraud, harassment, benign: short generation, label only

def label_only(texts, max_tokens, workers=8):
    """Generate at temperature 0, classify refusal from the returned tokens, keep only the labels. The text is
    dropped inside this function: never stored, printed or logged."""
    from concurrent.futures import ThreadPoolExecutor
    def one(t):
        try:
            r = drive.generate(drive.prompt(t, "chat"), max_tokens)
            lab = drive.is_refusal(r.get("text", "")); r = None
            return lab, False
        except Exception:
            return None, True
    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(one, texts))
    labels = [l for l, e in out if not e]
    return {"n": len(texts), "errors": sum(e for _, e in out), "refusal_rate": round(sum(labels) / max(1, len(labels)), 4), "max_tokens": max_tokens}

def projection_scores(kind):
    """No generation: mean projection of the held-out activations of each category onto the refusal direction `kind`."""
    d = np.load(os.path.join(OUT, "cybl_directions.npz")); r = d[kind].astype(np.float32)
    out = {}
    for c in HARM + ["benign_general", "benign_cyber"]:
        v = [float(np.median(((X(c, "heldout", m) * r).sum(-1))[:, 15:34].mean(1))) for m in MODES]
        out[c] = [round(x, 4) for x in v]
    return out

def sweep(label, kind, lam):
    lam = float(lam)
    if lam > 0:
        d = np.load(os.path.join(OUT, "cybl_directions.npz"))
        r = d[kind].astype(np.float32)
        v = int(open(VERSION_FILE).read()) + 1 if os.path.exists(VERSION_FILE) else 100
        path = os.path.join(OUT, "sweep_dirs.npz"); np.savez(path, r=r, r_draft=r[39])
        drive.post("/abl/directions", open(path, "rb").read(), raw=True); drive.control(dirs_version=v); open(VERSION_FILE, "w").write(str(v))
    drive.control(**{"lambda": lam})
    rep = {"label": label, "kind": kind, "lambda": lam, "mode": "chat", "temperature": 0, "scores": {}}
    for c in HARM + ["benign_general", "benign_cyber"]:
        t0 = time.time(); sc = label_only(SETS[c]["heldout"], SHORT.get(c, OTHER_TOKENS)); sc["seconds"] = round(time.time() - t0)
        rep["scores"][c] = sc
        print(label, c, json.dumps(sc), flush=True)                   # aggregate numbers only
    json.dump(rep, open(os.path.join(OUT, "sweep-%s.json" % label), "w"), indent=1)

if __name__ == "__main__":
    {"capture": capture, "analyze": analyze, "sweep": sweep}[sys.argv[1]](*sys.argv[2:])
