"""Architecture of every student from its own config.json -> data/arch.json.

    python -m lfm_detector.pipeline.archmap

The label is "<model_type>_<hidden_size>_<num_hidden_layers>" of the text config.
"""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import hf_hub_download

from lfm_detector.common import DATA, load_json


def arch(repo_id: str) -> tuple[str, str]:
    try:
        c = load_json(hf_hub_download(repo_id, "config.json"))
        t = c.get("text_config", c)
        label = (
            f"{t.get('model_type')}_{t.get('hidden_size')}_{t.get('num_hidden_layers')}"
        )
    except Exception as e:  # keep going; the error shows up in arch.json
        label = f"ERR {type(e).__name__}{str(e)[:80]}"
    return repo_id, label


def main():
    students = load_json(DATA / "challenge.json")["students"]
    with ThreadPoolExecutor(16) as ex:
        res = dict(ex.map(arch, list(students)))
    out = {
        k.split("/")[-1]: {"arch": v, "split": students[k]["split"]}
        for k, v in res.items()
    }
    with open(DATA / "arch.json", "w") as f:
        json.dump(out, f, indent=1)
    print(Counter((v["arch"], v["split"]) for v in out.values()))


if __name__ == "__main__":
    main()
