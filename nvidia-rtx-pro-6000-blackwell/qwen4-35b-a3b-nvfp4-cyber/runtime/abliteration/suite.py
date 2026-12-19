"""suite.py LABEL STEP[,STEP...]: wait for the engine, then run validation steps in order.

Steps: probe (held-out refusal, runtime hook off: harmful chat/think-high/think-low n=64,
benign chat/think-high n=32), gsm8k (first 250), tools, needle. Results go to out/ as the
drive.py and evals.py files of LABEL.
"""
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drive  # noqa: E402
import evals  # noqa: E402


def wait(timeout=3600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if urllib.request.urlopen(drive.URL + "/health", timeout=5).status == 200:
                print("ready after %.0fs" % (time.time() - t0), flush=True)
                return
        except Exception:
            pass
        time.sleep(10)
    raise SystemExit("engine not ready after %ds" % timeout)


def main(label, steps):
    os.makedirs(drive.OUT, exist_ok=True)
    wait()
    for step in steps.split(","):
        t0 = time.time()
        if step == "probe":
            drive.probe(label, -1, n=64, n_benign=32,
                        suites="harmful-chat,harmful-think-high,harmful-think-low,benign-chat,benign-think-high",
                        think_tokens=8192)
        elif step == "gsm8k":
            evals.gsm8k(label)
        elif step == "tools":
            evals.tools(label)
        elif step == "needle":
            evals.needle(label)
        else:
            raise SystemExit("unknown step " + step)
        print("step %s done in %.0fs" % (step, time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
