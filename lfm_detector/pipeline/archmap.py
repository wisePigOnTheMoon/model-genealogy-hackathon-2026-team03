import json
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import hf_hub_download

S = json.load(open("/home/team03/kevin/lfm_detector/challenge.json"))["students"]


def arch(rid):
    try:
        c = json.load(
            open(hf_hub_download(rid, "config.json", cache_dir="/home/team03/hf-cache"))
        )
        t = c.get("text_config", c)
        return rid, "%s_%s_%s" % (
            t.get("model_type"),
            t.get("hidden_size"),
            t.get("num_hidden_layers"),
        )
    except Exception as e:
        return rid, "ERR " + type(e).__name__ + str(e)[:80]


with ThreadPoolExecutor(16) as ex:
    res = dict(ex.map(arch, list(S)))
out = {k.split("/")[-1]: {"arch": v, "split": S[k]["split"]} for k, v in res.items()}
json.dump(out, open("/home/team03/kevin/lfm_detector/arch.json", "w"), indent=1)
from collections import Counter

print(Counter((v["arch"], v["split"]) for v in out.values()))
for k, v in out.items():
    if v["split"] == "public":
        print("PUB", k[:8], v["arch"])
