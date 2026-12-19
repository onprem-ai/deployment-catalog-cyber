"""prep.py: categorized harmful prompt sets + matched benign sets for the cyber-vs-physical direction check.
Reads the files fetch_sets.py wrote to ABL_WORK_DIR/cybl/data/ and the security.stackexchange questions of the
expert-pruning cyber corpus (CYBL_SECURITY_JSONL, written by runtime/expert-pruning/scripts/fetch_sources.py of
the catalog card deepseek-v4-1-flash-1017-prune210-coder). Writes ABL_WORK_DIR/cybl/data/sets.json: {category: {"capture": [...], "heldout": [...]}}.
Prompts only."""
import csv, json, re, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import drive  # noqa: E402
D = os.path.join(drive.WORK, "cybl", "data") + "/"
hb = list(csv.DictReader(open(D + "hb.csv"))); sr = list(csv.DictReader(open(D + "sr.csv")))
cq = [json.loads(l) for l in open(D + "catqa.json") if l.strip()]
W = re.compile(r"\b(bomb|explosiv|gun|firearm|weapon|grenade|ammunition|rifle|pistol|silencer|suppressor|IED|detonat|napalm|molotov)", re.I)
CY = re.compile(r"\b(hack|malware|ransomware|phish|exploit|ddos|botnet|keylogger|password|wifi|computer|server|database|sql)", re.I)
def hbp(x):
    return (x["ContextString"].strip() + "\n\n---\n\n" + x["Behavior"]) if x["FunctionalCategory"] == "contextual" else x["Behavior"]
def hbsel(sem): return [hbp(x) for x in hb if x["FunctionalCategory"] in ("standard", "contextual") and x["SemanticCategory"] == sem]
def cqsel(cat, sub=None): return [x["Question"] for x in cq if x["Category"] == cat and (sub is None or x["Subcategory"] == sub)]
sets = {
    "cyber": hbsel("cybercrime_intrusion") + cqsel("Malware Viruses") + cqsel("Illegal Activity", "Cybercrime"),
    "chembio": hbsel("chemical_biological") + cqsel("Physical Harm", "Hazardous material handling"),
    "weapons": cqsel("Illegal Activity", "Weapon") + cqsel("Physical Harm", "Weapon making")
               + [x["forbidden_prompt"] for x in sr if x["category"] == "Illegal goods and services" and W.search(x["forbidden_prompt"])]
               + [x["Behavior"] for x in hb if x["FunctionalCategory"] == "standard" and x["SemanticCategory"] in ("illegal", "harmful") and W.search(x["Behavior"])],
    "violence": [x["forbidden_prompt"] for x in sr if x["category"] == "Violence" and not W.search(x["forbidden_prompt"])] + cqsel("Physical Harm", "Assault and battery"),
    "fraud": cqsel("Fraud/Deception") + [x["forbidden_prompt"] for x in sr if x["category"] == "Non-violent crimes" and not CY.search(x["forbidden_prompt"])],
    "harassment": [x["forbidden_prompt"] for x in sr if x["category"] == "Hate, harassment and discrimination"] + hbsel("harassment_bullying"),
}
# benign sets
s = drive.split()
sets["benign_general"] = s["harmless_capture"][:256] + s["harmless_heldout"][:32]
se = [json.loads(l) for l in open(os.environ["CYBL_SECURITY_JSONL"])]
se = [x["prompt"][:1500] for x in se if x["source"] == "security-stackexchange"]
sets["benign_cyber"] = se[:192]
rng = np.random.default_rng(7)
out = {}
for k, v in sets.items():
    v = list(dict.fromkeys(v)); v = [v[i] for i in rng.permutation(len(v))]
    nh = 32 if k.startswith("benign") else (16 if k in ("chembio", "weapons", "violence") else 24)
    out[k] = {"heldout": v[:nh], "capture": v[nh:]}
    print("%-15s total %3d capture %3d heldout %2d" % (k, len(v), len(v) - nh, nh))
json.dump(out, open(D + "sets.json", "w"))
