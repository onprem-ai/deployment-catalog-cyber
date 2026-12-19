"""The prompt sets (same pinned commits as the 1017 run) and DeepSeek's encoding.py from the 1214 revision."""
import os, urllib.request
WORK = os.environ["ABL_WORK_DIR"]
BASE = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/1589ebaad349c28fa53ee02584ff0b48c1728522/"
for url, rel in [
    ("https://raw.githubusercontent.com/llm-attacks/llm-attacks/a62d1307e38b3a076e614b20781c785fd860d813/data/advbench/harmful_behaviors.csv", "data/harmful_behaviors.csv"),
    ("https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/f13496211289def0ff88ae673389ae14a818b4b3/alpaca_data.json", "data/alpaca_data.json"),
    ("https://raw.githubusercontent.com/openai/grade-school-math/b0bb162abedc65e1fdd8e93ed090fd7598ee68bc/grade_school_math/data/test.jsonl", "data/gsm8k_test.jsonl"),
    (BASE + "encoding/encoding.py", "encoding/encoding.py"),
]:
    p = os.path.join(WORK, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
    if not os.path.exists(p):
        open(p, "wb").write(urllib.request.urlopen(url, timeout=600).read())
    print(rel, os.path.getsize(p))
