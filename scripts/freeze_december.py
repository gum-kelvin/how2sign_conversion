"""Create the immutable December 17b comparison set from trusted local artifacts."""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from how2sign_pipeline.metadata import read_annotations

BASELINE = "daa4e9878c8d16b6f402093b303e657b60de47684c3b3c4b169f7bc9e6351200"
EXPECTED = {
    "train": (31165, 29261, 28769, "4d189fc4fbdf5bf864cda0e6c029572556dfea5fe7a7391da9edfcb0ea755b71"),
    "dev": (1741, 1734, 1717, "f1ac75aa671bcc4602bbdadc94582133f554ac994035895727df5fba6c70d9fd"),
    "test": (2357, 2348, 2302, "fe407dd69aed41dae97ff577aec15cb0707bdc6bcdffce0934d6539c827f22ce"),
}
STREAMS = {"clip-vit-large-patch14_feat_How2Sign": 2048, "mae_feat_How2Sign": 1024}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(condition, context):
    if not condition:
        raise ValueError(str(context))


def array_record(path, width):
    arr = np.load(path, allow_pickle=False)
    check(arr.ndim == 2 and arr.shape[1] == width and len(arr) and arr.dtype == np.float32
          and np.isfinite(arr).all() and arr.any(), path)
    return {"rows": len(arr), "sha256": sha(path)}


def inventory(data, dest):
    ev = data / "how2sign_evaluation"
    root = data / "how2sign_training"
    roll = ev / "rolling-pilot-20261128"
    old = ev / "how2sign-edm-run-20261217b"
    check(sha(old / "best_model.pt") == BASELINE, "unexpected comparison checkpoint")
    shutil.copytree(old, dest / "17b")
    files = {p.name: sha(p) for p in (dest / "17b").iterdir() if p.is_file()}
    check(files["best_model.pt"] == BASELINE, "copy verification failed")
    result = {"version": 1, "baseline": {"directory": "17b", "files": files,
              "dev_bleu4": 0.8599, "test_bleu4": 0.8323}, "splits": {}}
    seen, videos = set(), set()
    for mode, expected in EXPECTED.items():
        source = "val" if mode == "dev" else mode
        csv = data / "how2sign" / f"how2sign_realigned_{source}.csv"
        records = read_annotations(csv, source)
        ids = {x["fileid"] for x in records}
        check(len(ids) == len(records) and not ids & seen, mode)
        seen.update(ids)
        manifest = root / f"preprocess/How2Sign/{mode}_info_ml.npy"
        check(sha(manifest) == expected[3], manifest)
        active = [v for k, v in np.load(manifest, allow_pickle=True).item().items() if isinstance(k, int)]
        index = {v["fileid"]: i for i, v in enumerate(active)}
        check(len(index) == len(active) and index.keys() <= ids, mode)
        decisions, excluded = {}, {}
        if mode != "dev":
            ledger = roll / ("full-ledger" if mode == "train" else "test-ledger")
            for p in sorted(ledger.glob("batches/*/crop_decisions.json")):
                for d in json.loads(p.read_text())["decisions"]:
                    decisions[d["id"]] = d
            assembled = root if mode == "train" else data / "how2sign_training_test"
            excluded = {v["id"]: v for v in json.loads((assembled / "EXCLUSIONS.json").read_text())["exclusions"]}
        dirs = [root / "features" / s / mode for s in STREAMS]
        pairs = {f.stem for f in dirs[0].glob("*.npy")}
        check(pairs == {f.stem for f in dirs[1].glob("*.npy")} and pairs <= ids, mode)
        if mode != "dev":
            check(ids - pairs == excluded.keys(), mode)
        check((len(ids), len(pairs), len(active)) == expected[:3], mode)
        split_videos = set()
        samples = []
        for x in records:
            key = x["fileid"]
            i = index.get(key)
            d = decisions.get(key, {})
            row = {"id": key, "index": i, "source": x["source_id"], "video": x["source_video"],
                   "original": [x["start"], x["end"]], "text": x["text"]}
            if key in pairs:
                row["effective"] = [d.get("fallback_start", x["start"]), d.get("adjusted_end") or x["end"]]
                row["crop"] = d.get("reason", "historical_dev" if mode == "dev" else "realigned")
                features = {s: array_record(folder / (key + ".npy"), STREAMS[s])
                            for s, folder in zip(STREAMS, dirs)}
                length = sum(f["rows"] for f in features.values())
                check((length >= 14) == (i is not None), key)
                row.update(features=features, combined=length, repeat=max(0, 16-length),
                           status="active" if i is not None else "historical_below_14")
                if i is not None:
                    split_videos.add(x["raw_metadata"]["VIDEO_ID"])
                    if active[i]["text"] != x["text"]:
                        check(mode == "dev" and active[i]["text"].replace('"', '') == x["text"].replace('"', ''), key)
                        row["loader_text"] = active[i]["text"]
            else:
                check(i is None, key)
                row.update(status="excluded", reason=excluded.get(key, {}).get("reason", "historical_dev_exclusion"))
            samples.append(row)
        check(not videos & split_videos, "source leakage")
        videos.update(split_videos)
        result["splits"][mode] = dict(manifest_sha256=expected[3], source_sha256=sha(csv), samples=samples)
        print(mode, *expected[:3], "needs padding", sum(bool(v.get("repeat")) and v["index"] is not None for v in samples), flush=True)
    path = dest / "inventory.json"
    path.write_text(json.dumps(result, sort_keys=True, ensure_ascii=False))
    (dest / "inventory.sha256").write_text(sha(path) + "  inventory.json\n")
    print("inventory", sha(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    out = args.data / "how2sign_evaluation" / "inventory-v1"
    if out.exists():
        raise SystemExit("Refusing to replace a frozen inventory")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "freeze"
        inventory(args.data, stage)
        stage.rename(out)
