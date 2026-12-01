"""List the library entries a run has already processed, to resume it.

An entry is processed once it is either collected (it appears in an episode file) or abandoned
(it appears in an abandoned log). Give the resulting file to ``lac_datagen.generate
--skip_file`` with the same shard settings and a new output directory; the resumed run then
handles only the entries that are left, with the same random streams as an uninterrupted run.

    python -m lac_datagen.skiplist --raw <out_dir of the interrupted run> [<more runs> ...] \\
        --out skip.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence, Set

import numpy as np

from .merge import find_shard_files, read_abandoned


def processed_entries(raw_dirs: Sequence[Path]) -> Set[int]:
    """Collected and abandoned library indices under ``raw_dirs``."""
    done: Set[int] = set()
    for _sid, _run, _part, f in find_shard_files(raw_dirs):
        d = np.load(f, allow_pickle=True)
        done.update(int(x) for x in np.atleast_1d(d["sequential_local_idx"]))
    done |= read_abandoned(raw_dirs)
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", nargs="+", required=True, help="output directories of the runs so far")
    ap.add_argument("--extra", nargs="*", default=[], help="further skip lists (JSON) to include")
    ap.add_argument("--out", required=True, help="skip list to write (JSON list of library indices)")
    args = ap.parse_args()

    done = processed_entries([Path(d).resolve() for d in args.raw])
    print(f"[skiplist] processed entries (collected or abandoned): {len(done):,}")
    for p in args.extra:
        extra = set(int(x) for x in json.load(open(p)))
        done |= extra
        print(f"[skiplist] + {p}: {len(extra):,} entries (total {len(done):,})")
    with open(args.out, "w") as f:
        json.dump(sorted(done), f)
    print(f"[skiplist] wrote {args.out}")


if __name__ == "__main__":
    main()
