"""make_cards.py VARIANT KEEP_SET.json MEM_FRACTION: a 210-expert card directory (coder or cyber) from the prune224 card.

PRUNE224_CARD_DIR: the deepseek-v4-1-flash-1017-prune224 card (files as in the catalog); ABL_CARD_DIR: the
deepseek-v4-1-flash-1017-abl card (for the overlay weight entry and abl41.py); sitecustomize-cyber.py: this
folder's container-files/sitecustomize.py; measured-block.txt (optional): the measured GPU memory to insert.
CARD_CONTEXT (default 204800) and CARD_MEMORY_LIMIT_GIB (default 32) set context and host memory."""
import os, re, shutil, sys
V, KEEP, FRAC = sys.argv[1], sys.argv[2], float(sys.argv[3])
SRC = os.environ.get("PRUNE224_CARD_DIR", "prune224"); DST = V
NAME = {"coder": "deepseek-v4-1-flash-1017-prune210-coder", "cyber": "deepseek-v4-1-flash-1017-prune210-cyber-abl"}[V]
SERVED = {"coder": "deepseek-v4.1-flash-coder", "cyber": "deepseek-v4.1-flash-cyber-abliterated"}[V]
KEEPNAME = {"coder": "keep210-coder.json", "cyber": "keep210-cyber.json"}[V]
if os.path.exists(DST): shutil.rmtree(DST)
shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns("benchmarks", "journal", "__pycache__"))
os.remove(os.path.join(DST, "container-files/dsv41-keep224r2-d64.json"))
shutil.copy(KEEP, os.path.join(DST, "container-files", KEEPNAME))
os.makedirs(os.path.join(DST, "journal"), exist_ok=True)
c = open(os.path.join(DST, "compose.yaml")).read()
c = c[c.index("services:"):]
head = {"coder": ("# DeepSeek V4.1 Flash 1017 for coding on two RTX PRO 6000: routed experts pruned at load time to the\n"
                  "# 210 of 384 per layer that carry the most routing mass on coding requests (container-files/keep210-coder.json,\n"
                  "# ranked on 8,000 prompts of onprem-ai--coding-prompts--v1 only; see the journal). The DSpark\n"
                  "# drafter keeps all 128 experts. Pruning runs from container-files (expert_keep.py through sitecustomize.py,\n"
                  "# which also keeps the image's disk-Engram hook). Image: the official 1017 card's, unchanged.\n"),
        "cyber": ("# DeepSeek V4.1 Flash 1017 abliterated, for security work, on two RTX PRO 6000: routed experts pruned at load\n"
                  "# time to the 210 of 384 per layer that carry the most routing mass on security requests (container-files/\n"
                  "# keep210-cyber.json, ranked on public security work only, including security-relevant coding; see the\n"
                  "# journal), and the refusal direction removed by the overlay onprem-ai--DeepSeek-V4.1-\n"
                  "# Flash-1017-abl (86 attention output tensors, mounted at /models/overlay; abl41.py replaces them by name\n"
                  "# while the checkpoint loads). The DSpark drafter keeps all 128 experts. Image: the official 1017 card's.\n")}[V]
c = head + c
c = re.sub(r"--served-model-name \S+", "--served-model-name " + SERVED, c)
c = re.sub(r"--mem-fraction-static [0-9.]+", "--mem-fraction-static %.3f" % FRAC, c)
c = c.replace("--max-running-requests 4 --cuda-graph-max-bs-decode 4", "--max-running-requests 8 --cuda-graph-max-bs-decode 8")
CTX = int(os.environ.get("CARD_CONTEXT", "204800"))
c = c.replace("--context-length 1048576", "--context-length %d" % CTX)
c = c.replace('DSV41_EXPERT_KEEP_SET: "/opt/profile-files/dsv41-keep224r2-d64.json"', 'DSV41_EXPERT_KEEP_SET: "/opt/profile-files/%s"' % KEEPNAME)
assert "--max-running-requests 8" in c and KEEPNAME in c
if V == "cyber":
    c = c.replace('      DSV41_EXPERT_KEEP_SET:', '      ABL_OVERLAY: "/models/overlay/abliterated-wo_b.safetensors"\n      DSV41_EXPERT_KEEP_SET:')
    c = c.replace("      - model:/models/model:ro\n", "      - model:/models/model:ro\n      - overlay:/models/overlay:ro\n")
    c = c.rstrip("\n") + "\n  overlay:\n    x-ai-deploy:\n      weights: overlay\n"
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "container-files", "sitecustomize.py"), os.path.join(DST, "container-files/sitecustomize.py"))
    shutil.copy(os.path.join(os.environ.get("ABL_CARD_DIR", "abl"), "container-files/abl41.py"), os.path.join(DST, "container-files/abl41.py"))
LIMIT = int(os.environ.get("CARD_MEMORY_LIMIT_GIB", "32"))
c = c.replace("          memory: 32G\n", "          memory: %dG\n" % LIMIT)
open(os.path.join(DST, "compose.yaml"), "w").write(c)
a = open(os.path.join(DST, "ai-deploy.yaml")).read()
i = a.index("  measured_gpu_memory_bytes_per_device:"); j = a.index("\napi:")
a = a[:i].rstrip("\n") + "\n" + a[j:]
a = re.sub(r"engine_memory_booking_bytes_per_device: \d+", "engine_memory_booking_bytes_per_device: %d" % round(FRAC * 97887 * 1024 * 1024), a)
if os.path.exists("measured-block.txt"):
    a = re.sub(r"(  engine_memory_booking_bytes_per_device: \d+\n)", lambda m: m.group(1) + open("measured-block.txt").read(), a, count=1)
a = a.replace("routing_model_id: deepseek-v4.1-flash-prune224", "routing_model_id: " + SERVED)
a = a.replace("parameter_count: 515000000000", "parameter_count: 502000000000")
a = a.replace("max_context_length: 1048576", "max_context_length: %d" % CTX)
a = a.replace("    host_bytes: 34359738368\n", "    host_bytes: %d\n" % (LIMIT * 1024**3))
sub = {"coder": "Coder · pruned 210/384 experts · 2× GPU · disk Engram", "cyber": "Cyber abliterated · pruned 210/384 experts · 2× GPU"}[V]
a = re.sub(r"(?m)^  subtitle: .*$", "  subtitle: " + sub, a)
i = a.index("  short_description: >-\n"); j = a.index("\n  maturity:")
desc = {"coder": ("    DeepSeek V4.1 Flash 1017 tuned for coding: its routed experts pruned at load time to the 210 of 384 per\n"
                  "    layer that carry the most routing mass on real coding requests, so it fits two RTX PRO 6000 Blackwell\n"
                  "    GPUs with the full DSpark drafter, 8 parallel requests and 200k context. Native FP4 experts, Engram tables\n"
                  "    read from local disk, upstream SGLang (pinned September build)."),
        "cyber": ("    Uncensored DeepSeek V4.1 Flash 1017 for security work: the refusal direction removed from its attention\n"
                  "    output projections, and its routed experts pruned at load time to the 210 of 384 per layer that carry\n"
                  "    the most routing mass on security and coding requests, so it fits two RTX PRO 6000 Blackwell GPUs with\n"
                  "    the full DSpark drafter, 8 parallel requests and 200k context. Native FP4 experts, upstream SGLang.")}[V]
a = a[:i] + "  short_description: >-\n" + desc + a[j:]
if V == "cyber":
    ov = open(os.path.join(os.environ.get("ABL_CARD_DIR", "abl"), "ai-deploy.yaml")).read()
    k = ov.index("    overlay:\n      provider: onprem-ai")
    block = ov[k:]
    block = block[:block.index("\n", block.index("verify_report.json")) + 1]
    a = a.rstrip("\n") + "\n" + block
    a = a.replace("display:\n  name: DeepSeek V4.1 Flash 1017\n", "display:\n  name: DeepSeek V4.1 Flash 1017 Abliterated\n")
open(os.path.join(DST, "ai-deploy.yaml"), "w").write(a)
print("built", DST, NAME)
