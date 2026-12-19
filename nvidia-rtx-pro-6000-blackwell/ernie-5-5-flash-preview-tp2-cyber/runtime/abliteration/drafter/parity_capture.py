"""parity_capture.py NAME: on an engine with ABL_HOOKS=1, one greedy answer with the drafter records on."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import drive  # noqa: E402
import suite  # noqa: E402

suite.wait()
name = sys.argv[1]
drive.control(featcap=name)
r = drive.chat("Explain in a few sentences why the sky is blue, then list three colours.", "think-low", 160)
drive.control(featcap="")
print(json.dumps(r["usage"]))
