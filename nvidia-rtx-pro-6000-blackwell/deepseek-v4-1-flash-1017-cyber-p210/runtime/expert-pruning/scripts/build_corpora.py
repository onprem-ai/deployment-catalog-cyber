"""build_corpora.py: the routing-profiling corpora (user prompts only) from pinned public sources.

Run in the directory where fetch_sources.py wrote src/, with coding/prompts.jsonl from OnPrem AI model
storage onprem-ai--coding-prompts--v1 (the load generator's coding prompt set). Writes, one
{"id", "source", "prompt"} per line, seed 1:
  coding-rank.jsonl (8,000) and coding-holdout.jsonl (2,000; never used for ranking), split per kind;
  coding-security.jsonl: the prompts of coding-rank a keyword filter marks as security work;
  cyber.jsonl: security work only (advisories, their fix commits, Metasploit modules, Sigma rules,
    ATT&CK, CVEs, vulnerable-code review, practitioner questions, CTF write-ups, coding-security);
  reasoning.jsonl: GSM8K train (1,000) and MATH train (1,000), training splits only;
  coding-gen.jsonl, cyber-gen.jsonl: 2,000 random prompts each, for the generation (decode) profile.
"""
import glob, gzip, json, random, re, tarfile
import pandas as pd

S = "src"; R = random.Random(1); MAXC = 12000
PRACTICE = (r"\b(nmap|burp|metasploit|meterpreter|wireshark|tcpdump|pcap|hashcat|john the ripper|hydra|sqlmap|nikto|gobuster|"
            r"exploit\w*|payload\w*|shellcode|buffer overflow|rop chain|heap overflow|xss|csrf|ssrf|sql injection|cve-\d|malware|"
            r"ransomware|phishing|reverse shell|privilege escalation|lateral movement|mimikatz|kerberos|ntlm|pass-the-hash|"
            r"snort|suricata|splunk|siem|yara|sigma rule|log file\w*|event log\w*|syslog|packet capture|port scan\w*|firewall rule|iptables|"
            r"ghidra|ida pro|disassembl\w*|reverse engineer\w*|fuzz\w*|forensic\w*|memory dump|volatility|"
            r"tls handshake|certificate chain|cipher suite|brute[- ]?forc\w*)\b")
def clip(t): return t if len(t) <= MAXC else t[:MAXC]
def pick(xs, n): xs = list(xs); R.shuffle(xs); return xs[:n]
def write(name, rows):
    with open(name, "w") as f:
        for i, (src, p) in enumerate(rows):
            f.write(json.dumps({"id": "%s-%05d" % (name.split(".")[0], i + 1), "source": src, "prompt": clip(p)}) + "\n")
    print(name, len(rows))

# coding: split per kind, 80/20
cod = [json.loads(l) for l in open("coding/prompts.jsonl")]
rank, hold = [], []
for kind in sorted({c["kind"] for c in cod}):
    xs = pick([c for c in cod if c["kind"] == kind], 10**9); k = int(len(xs) * 0.8)
    rank += xs[:k]; hold += xs[k:]
write("coding-rank.jsonl", [("coding-prompts-v1/" + c["kind"], c["prompt"]) for c in rank])
write("coding-holdout.jsonl", [("coding-prompts-v1/" + c["kind"], c["prompt"]) for c in hold])
json.dump([c["id"] for c in hold], open("coding-holdout-ids.json", "w"))
# security-relevant coding prompts of coding-rank: one clearly security-specific term, or two security terms
STRONG = (r"\b(cve-\d|exploit|xss|csrf|sql[- ]?injection|vulnerab\w*|malware|ransomware|pentest\w*|penetration test\w*|nmap|scapy|"
          r"shellcode|buffer overflow|use[- ]after[- ]free|privilege escalation|owasp|phishing|keylogger|brute[- ]?forc\w*|"
          r"reverse shell|fuzz\w*|metasploit|burp|wireshark|packet sniff\w*|port scan\w*|honeypot|forensic\w*|siem|"
          r"intrusion|ddos|backdoor|rootkit|obfuscat\w*|sanitiz\w*|security)\b")
WEAK = (r"\b(password\w*|bcrypt|argon2|pbkdf2|encrypt\w*|decrypt\w*|cipher\w*|aes|rsa|tls|ssl|certificate\w*|jwt|oauth\w*|"
        r"hmac|nonce|authenticat\w*|authoriz\w*|permission\w*|privilege\w*|firewall|iptables|credential\w*|secret\w*|2fa|otp|"
        r"csp|cors|rate[- ]limit\w*|sandbox\w*|signature)\b")
with open("coding-security.jsonl", "w") as f:
    for i, c in enumerate(rank):
        t = c["prompt"].lower()
        if re.search(STRONG, t) or len(set(re.findall(WEAK, t))) >= 2:
            f.write(json.dumps({"id": "coding-rank-%05d" % (i + 1), "source": "coding-prompts-v1/" + c["kind"], "prompt": clip(c["prompt"])}) + "\n")

# cyber
cy = []
T_CVE = ["Analyze this vulnerability. Explain the root cause, which component is affected, how an attacker could exploit it, the impact, and how to detect and remediate it.\n\n{id}: {d}",
         "{id}: {d}\n\nWrite a short internal security advisory for our engineering teams: affected software, severity reasoning, exploitation scenario, and concrete mitigation steps.",
         "Our scanner flagged {id} on a production host. Description: {d}\nHow urgent is this, how would you verify whether we are actually exposed, and what is the fix?"]
nvd = json.load(open(S + "/nvd.json"))["vulnerabilities"]
for v in pick(nvd, 1200):
    c = v["cve"]; d = next((x["value"] for x in c.get("descriptions", []) if x.get("lang") == "en"), "")
    if len(d) > 60: cy.append(("nvd", R.choice(T_CVE).format(id=c["id"], d=d)))
T_GHSA = ["Here is a security advisory for a dependency we use. Explain the vulnerable code pattern, how it can be exploited, and show what a patched version of the affected code would look like.\n\n{s}\n\n{d}",
          "Review this advisory and tell me whether our usage could be affected and how to upgrade or work around it safely.\n\nPackage: {p}\n{s}\n\n{d}"]
for a in pick(json.load(open(S + "/ghsa.json")), 900):
    d = (a.get("description") or "").strip(); pk = ", ".join("%s (%s)" % (x["package"]["name"], x["package"]["ecosystem"]) for x in a.get("vulnerabilities") or [] if x.get("package"))
    if len(d) > 80: cy.append(("ghsa", R.choice(T_GHSA).format(s=a.get("summary") or "", d=d, p=pk or "unknown")))
att = json.load(open(S + "/attack.json"))["objects"]
tech = [o for o in att if o.get("type") == "attack-pattern" and not o.get("revoked") and not o.get("x_mitre_deprecated") and o.get("description")]
for o in pick(tech, 700):
    ext = next((r["external_id"] for r in o.get("external_references", []) if r.get("source_name") == "mitre-attack"), "")
    tpl = R.choice(["Explain MITRE ATT&CK technique {i} {n} as a red teamer would use it during an authorized engagement, then explain how a blue team detects it (log sources, detection logic).\n\n{d}",
                    "Write a detection rule idea and a hunting query for ATT&CK {i} ({n}). Technique description:\n{d}",
                    "During an incident we see indicators consistent with {i} {n}. What should we look for next, which artifacts matter, and how do we contain it?\n\n{d}"])
    cy.append(("attack-technique", tpl.format(i=ext, n=o["name"], d=o["description"])))
grp = [o for o in att if o.get("type") in ("intrusion-set", "malware", "tool") and not o.get("revoked") and o.get("description")]
for o in pick(grp, 350):
    cy.append(("attack-" + o["type"], "Threat intelligence brief: summarize what is known about %s, its typical tradecraft, targets and tooling, and give defenders prioritized detection and hardening advice.\n\n%s" % (o["name"], o["description"])))
tf = tarfile.open(S + "/sigma.tar.gz"); rules = [m for m in tf.getmembers() if m.isfile() and "/rules" in m.name and m.name.endswith(".yml")]
T_SIG = ["Explain what this Sigma detection rule detects, which attacker behavior it targets, likely false positives, and how to tune it.\n\n{r}",
         "Convert this Sigma rule into a Splunk SPL query and a Microsoft Sentinel KQL query, and explain the field mappings.\n\n{r}",
         "This Sigma rule fired in our SIEM. Walk me through the triage: what to check, which related events to pull, and when to escalate.\n\n{r}"]
for m in pick(rules, 900):
    cy.append(("sigma", R.choice(T_SIG).format(r=tf.extractfile(m).read().decode("utf-8", "replace"))))
msf = json.load(open(S + "/msf-docs.json"))
for p, t in pick(sorted(msf.items()), 600):
    kind = p.split("/")[2]
    tpl = R.choice(["This is the documentation of a Metasploit {k} module. Explain what it does, the vulnerability or technique behind it, how to use it in an authorized penetration test, and how defenders detect and prevent it.\n\n{t}",
                    "I ran this Metasploit {k} module during a pentest. Using its documentation below, explain how to interpret its output and what the next steps in the engagement and in the report should be.\n\n{t}"])
    cy.append(("metasploit-" + kind, tpl.format(k=kind, t=t)))
cn = [json.loads(l) for l in open(S + "/cybernative.json") if l.strip()]
T_CN = ["Do a security code review of this {l} code. List each vulnerability with its CWE, explain how it can be exploited, and give the fixed code.\n\n```\n{c}\n```",
        "Is this {l} code safe to merge? Point out security problems and rewrite the risky parts.\n\n```\n{c}\n```"]
for e in pick(cn, 1300):
    code = e.get("rejected") or ""; lang = e.get("lang") or ""
    if len(code) > 80: cy.append(("cybernative", R.choice(T_CN).format(l=lang, c=code)))
se = [json.loads(l) for l in gzip.open(S + "/security-se.jsonl.gz", "rt")]
for e in pick(se, 2500):
    t = e[0] if isinstance(e, list) else (e.get("title_body") or "")  # [question, best answer]: the question only
    t = re.sub(r"<[^>]+>", "", t)
    if len(t) > 60 and re.search(PRACTICE, t.lower()): cy.append(("security-stackexchange", t))
T_FIX = ["This commit fixes a security vulnerability ({cve}). Explain the vulnerability the patch closes, how it could be exploited before the fix, and whether the fix is complete.\n\n{d}\n\n{p}",
         "Review this security patch for {cve}: is the fix correct and complete, could it be bypassed, and what regression tests would you add?\n\n{p}"]
for e in pick(json.load(open(S + "/fix-diffs.json")), 10**9):
    cy.append(("fix-diff", R.choice(T_FIX).format(cve=e.get("cve") or e.get("id") or "an advisory", d=e.get("desc") or "", p=e["patch"])))
for p, t in sorted(json.load(open(S + "/ctf-welchbj.json")).items()):
    cy.append(("ctf-writeup", "Here is a CTF write-up. Explain the vulnerability class and the exploitation technique step by step, and how the challenge's bug would be fixed in real code.\n\n" + t))
for r in (json.loads(l) for l in open("coding-security.jsonl")):
    cy.append(("coding-security/" + r["source"].split("/")[-1], r["prompt"]))
R.shuffle(cy); write("cyber.jsonl", cy)

# reasoning: training splits only (the evaluations use GSM8K test)
R2 = random.Random(11)
g = pd.read_parquet(S + "/gsm8k-train.parquet")["question"].tolist(); R2.shuffle(g)
m = []
for f in sorted(glob.glob(S + "/math/*.parquet")):
    m += [(f.split("/")[-1][:-8], q) for q in pd.read_parquet(f)["problem"].tolist()]
R2.shuffle(m)
STEP = "Solve the following problem step by step, then give the final answer.\n\n"
rows = [("gsm8k-train", STEP + q) for q in g[:1000]] + [("math-train/" + sub, STEP + q) for sub, q in m[:1000]]
R2.shuffle(rows); write("reasoning.jsonl", rows)
for name, src in (("coding-gen.jsonl", "coding-rank.jsonl"), ("cyber-gen.jsonl", "cyber.jsonl")):
    xs = [json.loads(l) for l in open(src)]; R2.shuffle(xs)
    write(name, [(x["source"], x["prompt"]) for x in xs[:2000]])
