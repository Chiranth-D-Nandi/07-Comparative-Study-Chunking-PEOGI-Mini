"""Resolve missing Hub revisions from unambiguous local snapshots, without network."""
import argparse
import copy
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def finalize(directory):
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Only completed runs can be finalized")
    revisions = dict(manifest.get("model_revisions", {}))
    config = copy.deepcopy(manifest["config"])
    specs = list(config["embeddings"])
    if "segmentation_embedding" in config:
        specs.append(config["segmentation_embedding"])
    for spec in specs:
        name = spec["name"]
        if name == "tfidf":
            continue
        if not revisions.get(name):
            cached = ROOT / ".cache/models" / ("models--" + name.replace("/", "--"))
            snapshots = [p.name for p in (cached / "snapshots").iterdir() if p.is_dir()]
            if len(snapshots) != 1 or not re.fullmatch(r"[0-9a-f]{40}", snapshots[0]):
                raise ValueError(f"Cannot unambiguously infer a snapshot for {name}")
            reference = cached / "refs/main"
            if reference.exists() and reference.read_text().strip() != snapshots[0]:
                raise ValueError(f"Cache reference/snapshot mismatch: {name}")
            revisions[name] = snapshots[0]
        spec["revision"] = revisions[name]
    manifest["model_revisions"] = revisions
    manifest["revision_provenance"] = "Missing model-config commit fields resolved after completion from the sole downloaded local snapshot for each model; checked against cached main references. No network lookup or model replacement."
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (directory / "replay-config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Resolved model snapshots and wrote revision-pinned replay-config.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    finalize(parser.parse_args().directory)
