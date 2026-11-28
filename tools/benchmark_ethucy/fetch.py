"""Fetch the canonical ETH/UCY leave-one-scene-out split files (plan: docs/BENCHMARK_ETHUCY.md).

    python -m tools.benchmark_ethucy.fetch            # download into data/eth_ucy_std/ (untracked), check hashes
    python -m tools.benchmark_ethucy.fetch --check    # only check the hashes of files already on disk

Source: the Social-GAN split files (Gupta et al. 2018; train/, val/, test/ per held-out scene), as committed in the
Trajectron++ repository, github.com/StanfordASL/Trajectron-plus-plus at commit 1031c7bd1a444273af378c1ec1dcca907ba59830,
folder experiments/pedestrians/raw/<fold>/{train,val,test}/. Social-GAN itself only links a Dropbox zip
(scripts/download_data.sh at sgan commit 691231e), so a pinned git copy is used. The Trajectron++ code is MIT licensed;
the data files carry no licence of their own (ETH: Pellegrini et al. 2009, UCY: Lerner et al. 2007, research use).
The files are never committed; their SHA-256 hashes are (tools/benchmark_ethucy/hashes.sha256).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/eth_ucy_std"
HASHES = Path(__file__).with_name("hashes.sha256")
COMMIT = "1031c7bd1a444273af378c1ec1dcca907ba59830"
BASE = f"https://raw.githubusercontent.com/StanfordASL/Trajectron-plus-plus/{COMMIT}/experiments/pedestrians/raw"

TRAIN_ALL = ["biwi_eth", "biwi_hotel", "crowds_zara01", "crowds_zara02", "crowds_zara03", "students001",
             "students003", "uni_examples"]
TEST = {"eth": ["biwi_eth"], "hotel": ["biwi_hotel"], "univ": ["students001", "students003"],
        "zara1": ["crowds_zara01"], "zara2": ["crowds_zara02"]}
FOLDS = list(TEST)


def file_list():
    """Relative paths <fold>/<split>/<name>.txt exactly as in the repository."""
    out = []
    for fold, test in TEST.items():
        out += [f"{fold}/test/{n}.txt" for n in test]
        for split in ("train", "val"):
            out += [f"{fold}/{split}/{n}_{split}.txt" for n in TRAIN_ALL if n not in test]
    return out


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check():
    want = dict(line.split()[::-1] for line in HASHES.read_text().splitlines() if line.strip())
    bad = [r for r, h in want.items() if not (OUT / r).exists() or sha(OUT / r) != h]
    if bad:
        raise SystemExit(f"HASH CHECK FAILED for {len(bad)} file(s): {bad[:5]}")
    print(f"{len(want)} files in {OUT.relative_to(ROOT)} match {HASHES.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        check(); return
    rel = file_list()
    for r in rel:
        p = OUT / r
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(f"{BASE}/{r}", timeout=60) as resp:
                p.write_bytes(resp.read())
    if HASHES.exists():
        check()
    else:
        HASHES.write_text("".join(f"{sha(OUT / r)}  {r}\n" for r in rel))
        print(f"wrote {len(rel)} hashes to {HASHES}")


if __name__ == "__main__":
    sys.exit(main())
