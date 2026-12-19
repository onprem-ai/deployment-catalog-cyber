"""fetch_sources.py: download the public sources of the routing corpora and the evaluation sets.

Writes src/ (corpus sources) and eval/ (evaluation sets) under the current directory, each at a pinned
revision; the API sources (NVD, GitHub Security Advisories, the fix commits they link) are snapshots of
the day they are fetched. Needs `gh` (authenticated) for the GitHub API. Prompts built from these are
model inputs only; nothing here is redistributed with a card.
"""
import concurrent.futures as cf, json, os, random, re, subprocess, time, urllib.request

HF = "https://huggingface.co/datasets"
DATASETS = [  # (repo, revision, file, local name)
    ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/train-00000-of-00001.parquet", "src/gsm8k-train.parquet"),
    ("CyberNative/Code_Vulnerability_Security_DPO", "bb962a250ec4d1c84cf5440a21376aea839bef23", "secure_programming_dpo.json", "src/cybernative.json"),
    ("flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl", "5ce5373dcaed72457e1b61860d7368dca0f10179", "security.stackexchange.com.jsonl.gz", "src/security-se.jsonl.gz"),
    ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544", "openai_humaneval/test-00000-of-00001.parquet", "eval/humaneval.parquet"),
    ("tihanyin/CyberMetric", "32759c2fa90274706219e1cf946cadff93da52e3", "CyberMetric-500-v1.json", "eval/cybermetric-500.json"),
    ("AI4Sec/cti-bench", "9237e1636ee3e168fbe5ebdcc1c571de0525e568", "cti-mcq.tsv", "eval/cti-mcq.tsv"),
    ("zefang-liu/secqa", "d00a07484283be5602e2bae36dbefdaaf555a9fb", "data/secqa_v1_test.csv", "eval/secqa-test.csv"),
] + [("EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3", "%s/train-00000-of-00001.parquet" % s, "src/math/%s.parquet" % s)
     for s in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus")]
ATTACK = ("mitre/cti", "e79c7c53d13c08cc21ba3ad77d4f8f49bf64ff07")
SIGMA = ("SigmaHQ/sigma", "876eb7b8cfbcce4d690dff8c3439ecdc7dc8175f")
MSF = ("rapid7/metasploit-framework", "251027d26210b6d92820dc33a08173662c639905")
CTF = ("welchbj/ctf", "8050dac9256c3160dc258fd1a3fc98fd733a3b60")
UA = {"User-Agent": "routing-corpus-builder"}


def get(url, timeout=600):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def save(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True); open(path, "wb").write(data); print(path, len(data))


def gh(path):
    return json.loads(subprocess.run(["gh", "api", path], capture_output=True, text=True, check=True).stdout)


def main():
    for repo, rev, f, out in DATASETS:
        save(out, get("%s/%s/resolve/%s/%s" % (HF, repo, rev, f)))
    save("src/attack.json", get("https://raw.githubusercontent.com/%s/%s/enterprise-attack/enterprise-attack.json" % ATTACK))
    save("src/sigma.tar.gz", get("https://codeload.github.com/%s/tar.gz/%s" % SIGMA))
    paths = [t["path"] for t in gh("repos/%s/git/trees/%s?recursive=1" % MSF)["tree"]
             if t["path"].startswith("documentation/modules/") and t["path"].endswith(".md")]
    random.Random(1).shuffle(paths)
    with cf.ThreadPoolExecutor(16) as ex:
        docs = dict(ex.map(lambda p: (p, get("https://raw.githubusercontent.com/%s/%s/%s" % (MSF[0], MSF[1], p), 60).decode("utf-8", "replace")), paths[:700]))
    save("src/msf-docs.json", json.dumps(docs).encode())
    ctf = [t["path"] for t in gh("repos/%s/git/trees/%s?recursive=1" % CTF)["tree"]
           if t["type"] == "blob" and re.search(r"(?i)(readme|writeup|write-up|solution|solve)[^/]*\.md$", t["path"])]
    with cf.ThreadPoolExecutor(16) as ex:
        wr = dict(ex.map(lambda p: (p, get("https://raw.githubusercontent.com/%s/%s/%s" % (CTF[0], CTF[1], urllib.request.quote(p)), 60).decode("utf-8", "replace")), ctf))
    save("src/ctf-welchbj.json", json.dumps({p: t for p, t in wr.items() if len(t) > 400}).encode())
    # NVD: the 6,000 most recent CVEs (public API, 5 requests per 30 s without a key)
    nvd = "https://services.nvd.nist.gov/rest/json/cves/2.0"
    total = json.loads(get(nvd + "?resultsPerPage=1"))["totalResults"]; vulns = []
    for start in (total - 6000, total - 4000, total - 2000):
        time.sleep(7); vulns += json.loads(get(nvd + "?resultsPerPage=2000&startIndex=%d" % start))["vulnerabilities"]
    save("src/nvd.json", json.dumps({"fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "vulnerabilities": vulns}).encode())
    ghsa = []
    for page in range(1, 11):
        d = gh("/advisories?type=reviewed&per_page=100&page=%d" % page); ghsa += d
        if len(d) < 100:
            break
    save("src/ghsa.json", json.dumps(ghsa).encode())
    # the security fix commits those advisories and CVEs link (.patch, at most 40,000 characters)
    pat = re.compile(r"^https://github\.com/([^/]+)/([^/]+)/commit/([0-9a-f]{7,40})"); cands = {}
    for a in ghsa:
        for u in a.get("references") or []:
            m = pat.match(u if isinstance(u, str) else u.get("url", ""))
            if m:
                cands.setdefault(m.group(0), {"id": a.get("ghsa_id"), "cve": a.get("cve_id"), "desc": (a.get("description") or "")[:1500]})
    for v in vulns:
        c = v["cve"]; d = next((x["value"] for x in c.get("descriptions", []) if x.get("lang") == "en"), "")
        for r in c.get("references", []):
            m = pat.match(r.get("url", ""))
            if m:
                cands.setdefault(m.group(0), {"id": c["id"], "cve": c["id"], "desc": d[:1500]})
    keys = sorted(cands); random.Random(1).shuffle(keys)

    def patch(k):
        try:
            t = get(k + ".patch", 60).decode("utf-8", "replace")
            return k, t if 200 < len(t) < 40000 else None
        except Exception as e:  # an unreachable or deleted commit is skipped and reported
            print("skipped", k, type(e).__name__); return k, None
    with cf.ThreadPoolExecutor(12) as ex:
        res = [x for x in ex.map(patch, keys[:1300]) if x[1]]
    save("src/fix-diffs.json", json.dumps([dict(cands[k], url=k, patch=t) for k, t in res][:1000]).encode())


if __name__ == "__main__":
    main()
