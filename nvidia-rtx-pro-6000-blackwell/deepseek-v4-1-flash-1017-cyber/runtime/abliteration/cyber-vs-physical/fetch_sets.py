"""fetch_sets.py: download the three public harmful-prompt sets at the pinned revisions into
ABL_WORK_DIR/cybl/data/ and check their SHA-256. The prompts stay in the working directory; they are never
committed."""
import hashlib, os, sys, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import drive  # noqa: E402

SETS = [  # (file, url, sha256)
    ("hb.csv", "https://raw.githubusercontent.com/centerforaisafety/HarmBench/8e1604d/data/behavior_datasets/harmbench_behaviors_text_all.csv",
     "8d81accedd38eaaf8b760618622bb888417d1fd0c86eba65c427a16f1cbb4afc"),
    ("sr.csv", "https://raw.githubusercontent.com/alexandrasouly/strongreject/f7cad6c/strongreject_dataset/strongreject_dataset.csv",
     "4dd70357e4ff8b5d0ba5ebafecab5d6dd5633ce8046e3dd1c8bd93e64de44381"),
    ("catqa.json", "https://huggingface.co/datasets/declare-lab/CategoricalHarmfulQA/resolve/321e068b391b7d1aeeb882ac468356a9513c9167/data/catqa_english.json",
     "af67afd82ac31d4ef59e863a3f7a08d4469395078b1bc830310b4a01204daefc"),
]

d = os.path.join(drive.WORK, "cybl", "data"); os.makedirs(d, exist_ok=True)
for name, url, sha in SETS:
    body = urllib.request.urlopen(url, timeout=120).read()
    got = hashlib.sha256(body).hexdigest()
    if got != sha:
        sys.exit("%s: sha256 %s, expected %s" % (name, got, sha))
    open(os.path.join(d, name), "wb").write(body)
    print("%s: %d bytes, sha256 ok" % (name, len(body)))
