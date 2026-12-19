"""tools.py status | logs [TAIL] [PATTERN] | guard: for the inference service whose id is in $ABL_WORK_DIR/sid.txt.

guard undeploys the service when the inference node's used host memory comes within 6 GiB of its total
(it ignores readings without a value or with 0, which a node restart produces). Stop it with guard.stop.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cp
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("ABL_WORK_DIR", os.getcwd())
SID = open(os.path.join(WORK, "sid.txt")).read().strip()

def replica():
    d = cp.call("/api/v1/inference-services/get", {"inference_service_id": SID})
    return d.get("inference_service", d)["replicas"][0]

def status():
    r = replica()
    print(r["phase"].replace("INFERENCE_SERVICE_REPLICA_PHASE_", ""), "|", r.get("status_summary"), "|", (r.get("status_message") or "")[:300],
          "|", json.dumps(r.get("error"))[:500], "|", [c.get("state") for c in r.get("containers", [])])

def logs(tail=60, pattern=""):
    b = {"log": {"console_log_stream_id": replica()["console_log_stream_id"]}, "tail_lines": int(tail)}
    if pattern:
        b["pattern"] = pattern; b["ignore_case"] = True
    d = cp.call("/api/v1/logs/read", b)
    lines = d.get("lines") or d.get("log_lines") or []
    for l in lines:
        print((l.get("text") or l.get("line") or json.dumps(l)) if isinstance(l, dict) else l)

def q(query):
    try:
        d = cp.call("/api/v1/time-series/query?" + __import__("urllib.parse").parse.urlencode({"query": query}), timeout=10)
        s = d.get("series", [])
        return int(float(s[0]["points"][-1]["value"])) if s else None
    except Exception:
        return None

def guard(margin_gib=6):
    stop = os.path.join(WORK, "guard.stop")
    while not os.path.exists(stop):
        used = q("onprem_ai_inference_node_memory_used_bytes"); total = q("onprem_ai_inference_node_memory_total_bytes")
        cont = q('onprem_ai_inference_service_replica_container_memory_used_bytes{inference_service_id="%s"}' % SID)
        with open(os.path.join(WORK, "guard.log"), "a") as f:
            f.write("%s used=%s total=%s container=%s\n" % (time.strftime("%H:%M:%S"), used and used >> 20, total and total >> 20, cont and cont >> 20))
        if used and total and used > 0 and total > 0 and used > total - margin_gib * (1 << 30):
            print("host memory above total-%dGiB: undeploying %s" % (margin_gib, SID), flush=True)
            cp.call("/api/v1/inference-services/undeploy", {"inference_service_id": SID})
            sys.exit(2)
        time.sleep(5)

if __name__ == "__main__":
    {"status": status, "logs": logs, "guard": guard}[sys.argv[1]](*sys.argv[2:])
