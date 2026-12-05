"""Convert a family-level split file into the flat split file build_metadata.py reads.

    python dataset_toolkits/convert_splits.py <family splits.json> <flat splits.json>
"""
import argparse
import collections
import json


def convert(src):
    """{"families": {"<Category>/<family>": {"split": "train" | "test", "paths": [object paths, ...]}, ...}} ->
    {"train": ["<Category>/<object>", ...], "test": [...]}. An object key is the last two components of its path
    (".../Dishwasher/abo_X-0" -> "Dishwasher/abo_X-0"). Families whose split is neither train nor test are returned as
    skipped."""
    d = json.load(open(src))
    fams = d.get("families")
    if not isinstance(fams, dict):
        raise SystemExit(f"{src}: no 'families' dict -- not a family-level split file")
    out = collections.defaultdict(list)
    skipped = []
    for name, f in fams.items():
        s = f.get("split")
        for p in f.get("paths", []):
            key = "/".join(p.strip("/").split("/")[-2:])
            if s in ("train", "test"):
                out[s].append(key)
            else:
                skipped.append((s, key))
    return {k: sorted(v) for k, v in out.items()}, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help='family-level split file {"families": {"<Category>/<family>": {"split", "paths"}}}')
    ap.add_argument("dst", help='flat split file to write, {"train": ["<Category>/<object>", ...], "test": [...]}')
    a = ap.parse_args()
    splits, skipped = convert(a.src)
    print(f"{a.src} -> {a.dst}")
    for k, v in sorted(splits.items()):
        print(f"  {k}: {len(v)}")
    if skipped:
        print(f"  WARNING {len(skipped)} object(s) with no train/test split: {skipped[:5]}")
    json.dump(splits, open(a.dst, "w"), indent=1)
    print(f"  wrote {sum(len(v) for v in splits.values())} objects")


if __name__ == "__main__":
    main()
