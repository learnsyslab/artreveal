"""Hidden-part list of a dataset root: movable parts that no rest-state conditioning view shows.

    python dataset_toolkits/hidden_parts.py --root <dataset root>
"""
import os
import sys
import json
import argparse

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from artreveal.datasets.hidden_parts import load_hidden_parts  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='Recompute the hidden-part list of a dataset root')
    ap.add_argument('--root', required=True,
                    help='dataset root; the list is removed and recomputed from metadata.csv and '
                         'renders_cond/<key>/seg (the loaders read an existing list as is, so rerun this whenever '
                         'objects are added)')
    ap.add_argument('--min_px', type=int, default=300,
                    help='a part is hidden when its mask covers fewer pixels in every view (knobs use a lower '
                         'threshold); writes <root>/enclosed_parts_<min_px>px.json {key: [instance, ...]}')
    a = ap.parse_args()
    name = f'enclosed_parts_{a.min_px}px.json'
    if os.path.exists(os.path.join(a.root, name)):
        os.remove(os.path.join(a.root, name))
    hidden = load_hidden_parts(a.root, pd.read_csv(os.path.join(a.root, 'metadata.csv')), a.min_px, json_name=name)
    print('hidden parts:', json.dumps({k: sorted(v) for k, v in hidden.items()}))


if __name__ == '__main__':
    main()
