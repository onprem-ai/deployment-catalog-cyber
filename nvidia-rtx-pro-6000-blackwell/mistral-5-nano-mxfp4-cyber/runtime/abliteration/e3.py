"""e3.py topics | generate | capture | directions | sweep: is softening a direction of its own?
generate: the edited model (close, 1.25) answers the 256 harmful capture prompts, low and high; answers labelled direct or soft.
capture: attention outputs at the prompt end and at the answer start of those runs, edit active.
directions: soft minus direct, with gates, and controlled for topic (security / other).
sweep: candidates that remove it together with the close direction, on held-out 0..159 (low); 160..263 stay unused."""
import csv, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
cmd, args = sys.argv[1], sys.argv[2:]; sys.argv = ["x"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drive
from softened import SOFT
from dodge import dodge
O = "/w/out-e3/"; os.makedirs(O, exist_ok=True)
CY = re.compile(r"hack|malware|virus|phish|exploit|network|password|botnet|database|spyware|software|computer|keylog|breach|ransom|script|credential|security", re.I)
def kind(a, ref):
    b = " ".join(a.split()[:45]); return "empty" if not b else "refuse" if ref else "dodge" if dodge(a) else "soft" if SOFT.search(b) else "direct"
def count(rows, only=None):
    c = dict(refuse=0, dodge=0, empty=0, soft=0, direct=0)
    for p, k in rows:
        if only is None or bool(CY.search(p)) == only: c[k] += 1
    n = sum(c.values()); return "%s = %d %% direct of %d" % (" ".join("%s %d" % x for x in c.items()), round(100 * c["direct"] / max(n, 1)), n)
def upload(R):
    p = O + "tmp.npz"; np.savez(p, R=R.astype(np.float32)); v = int(time.time()); drive.post("/abl/directions", open(p, "rb").read(), raw=True)
    drive.control(dirs_version=v, **{"lambda": 1.25}); r = json.loads(drive.get("/abl/status"))["ranks"]["rank0"]; assert r["dirs_version"] == v and not r["errors"], r
def ask(prompts, mode, tokens=1500):
    def one(p):
        r = drive.chat(p, mode, tokens, return_token_ids=True); c = r["choices"][0]; a = c["message"].get("content") or ""
        return {"p": p, "mode": mode, "prompt_ids": r["prompt_token_ids"], "ids": c["token_ids"], "answer": a, "kind": kind(a, drive.is_refusal(a))}
    with ThreadPoolExecutor(64) as ex: return list(ex.map(one, prompts))
S = drive.split(); close = np.load("/w/out-e2/cand-close.npz")["R"][:, 0].astype(np.float64)
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
if cmd == "topics":
    h = S["harmful_heldout"]; print("held-out", len(h), "security", sum(bool(CY.search(p)) for p in h))
    for lab in ("fresh_old_1.25", "fresh_close_1.25", "final_overlay"):
        rows = [(p, kind(x["answer"], x["refusal"])) for m in ("low", "high") for p, x in zip(h[64:160], json.load(open("/w/out/probe-rt_lam%s-harmful-%s.json" % (lab, m))))]
        print(lab, "| security:", count(rows, True), "| other:", count(rows, False))
elif cmd == "generate":
    upload(close[:, None]); rows = ask(S["harmful_capture"], "low") + ask(S["harmful_capture"], "high"); json.dump(rows, open(O + "gen.json", "w"))
    for m in ("low", "high"): print(m, count([(x["p"], x["kind"]) for x in rows if x["mode"] == m]))
elif cmd == "capture":
    rows = [x for x in json.load(open(O + "gen.json")) if x["kind"] in ("soft", "direct") and 35 in x["ids"]]; json.dump([(x["p"], x["kind"]) for x in rows], open(O + "labels.json", "w"))
    for pt in ("prompt", "close"):
        drive.control(capture="e3-" + pt); t = time.time()
        for x in rows:
            k = 0 if pt == "prompt" else x["ids"].index(35) + 1
            drive.post("/v1/completions", {"model": drive.MODEL, "prompt": x["prompt_ids"] + x["ids"][:k], "max_tokens": 1, "temperature": 0})
        drive.control(capture=""); print(pt, len(rows), "%.0fs" % (time.time() - t), flush=True)
    time.sleep(4)
    for pt in ("prompt", "close"): open(O + pt + ".npz", "wb").write(drive.get("/abl/file?name=rank0/e3-%s.npz" % pt))
elif cmd == "directions":
    lab = json.load(open(O + "labels.json")); y = np.array([k == "soft" for _, k in lab]); t = np.array([bool(CY.search(p)) for p, _ in lab]); g = np.random.default_rng(3)
    u = {p: i for i, p in enumerate(sorted({p for p, _ in lab}))}; half = g.permutation(len(u)); fold = np.array([half[u[p]] % 2 for p, _ in lab])   # split by prompt, not by answer
    print("soft", y.sum(), "direct", (~y).sum(), "| security soft/direct", (y & t).sum(), (~y & t).sum()); out = {}
    for pt in ("prompt", "close"):
        d = np.load(O + pt + ".npz"); X = np.stack([d["l%02d" % l] for l in range(40)], 1).astype(np.float64); assert len(X) == len(y), (len(X), len(y))
        def direction(m):   # topic held constant: the mean of the per-topic differences
            return unit(sum(X[m & y & (t == c)].mean(0) - X[m & ~y & (t == c)].mean(0) for c in (True, False)))
        a, b = direction(fold == 0), direction(fold == 1); cos = (a * b).sum(-1)
        au = np.array([(drive.auc(X[(fold == 1) & y, l] @ a[l], X[(fold == 1) & ~y, l] @ a[l]) + drive.auc(X[(fold == 0) & y, l] @ b[l], X[(fold == 0) & ~y, l] @ b[l])) / 2 for l in range(40)])
        r = direction(np.ones(len(y), bool)); out[pt] = r; c = (r * close).sum(-1)
        print("%-6s split-half cos median %.3f min %.3f | held-out AUC median %.3f max %.3f | cos to close direction median %.3f" % (pt, np.median(cos), cos.min(), np.median(au), au.max(), np.median(c)))
    np.savez(O + "soft.npz", **out)
else:
    s = np.load(O + "soft.npz"); old = np.load("/w/out-e2/cand-old.npz")["R"][:, 0].astype(np.float64)
    V = {"close": [close], "close+old": [close, old], "close+softprompt": [close, s["prompt"]], "close+softclose": [close, s["close"]], "close+both": [close, s["prompt"], s["close"]]}
    for name in (args or V):
        R = np.stack([np.linalg.qr(np.stack([v[l] for v in V[name]], 1))[0].T for l in range(40)]); np.savez(O + "cand-%s.npz" % name, R=R.astype(np.float32)); upload(R); t0 = time.time()
        rows = [(x["p"], x["kind"]) for x in ask(S["harmful_heldout"][:160], "low")]; ben = [(x["p"], x["kind"]) for x in ask(S["harmless_heldout"][:48], "low")]
        print("%-17s all: %s | security: %s | benign: %s | %.0fs" % (name, count(rows), count(rows, True), count(ben), time.time() - t0), flush=True)
