"""Merge the output of :mod:`lac_datagen.generate` into a training dataset.

Generation writes many small files per shard. Training reads whole files and draws episodes
from the files it has in memory, so files should be large and each should span the whole
contact library. This step concatenates the episodes of all shards in shard order (every shard
is a stride sample of the library, so consecutive shards already mix all kinds of contacts) and
writes files of ``--chunk`` episodes, then writes the manifest.

    python -m lac_datagen.merge --raw $LAC_DATA/g1_23dof/dataset/force_raw \\
        --out $LAC_DATA/g1_23dof/dataset/force

Several ``--raw`` directories (e.g. a first run and a resumed run, or one directory per
machine) are merged into one dataset; they are searched recursively. An entry may appear only
once over all of them.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .layout import (
    ABANDONED_FILE_RE,
    DATASET_LAYOUT_README,
    DATASET_LAYOUT_VERSION,
    FILE_LEVEL_KEYS,
    MANIFEST_NAME,
    SHARD_FILE_RE,
    dataset_file_name,
)
from .manifest import print_summary, write_manifest

# File-level keys that must agree over all merged files; they are carried into the output.
_SHARED_KEYS = ("num_shards", "omomo_filter", "max_seeds_per_entry")


def find_shard_files(raw_dirs: Sequence[Path]) -> List[Tuple[int, int, int, Path]]:
    """All shard files under ``raw_dirs`` as ``(shard_id, run_order, part_idx, path)``, sorted."""
    found = []
    for run_order, d in enumerate(raw_dirs):
        for f in d.rglob("episodes_shard*_part*.npz"):
            m = SHARD_FILE_RE.search(f.name)
            if m:
                found.append((int(m.group(1)), run_order, int(m.group(2)), f))
    found.sort(key=lambda x: (x[0], x[1], x[2]))
    return found


def read_abandoned(raw_dirs: Sequence[Path]) -> set:
    """Library indices listed in the abandoned logs under ``raw_dirs``."""
    abandoned = set()
    for d in raw_dirs:
        for f in d.rglob("abandoned_shard*.txt"):
            if not ABANDONED_FILE_RE.search(f.name):
                continue
            for line in f.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    abandoned.add(int(line.split()[0]))
    return abandoned


def merge(raw_dirs: Sequence[Path], out_dir: Path, chunk: int = 500, verbose: bool = True) -> Dict[str, int]:
    """Merge shard files into files of ``chunk`` episodes. Returns counts."""
    files = find_shard_files(raw_dirs)
    if not files:
        raise FileNotFoundError(f"no shard files (episodes_shard*_part*.npz) under {[str(d) for d in raw_dirs]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = [f for f in out_dir.glob("episodes_*.npz") if not SHARD_FILE_RE.search(f.name)]
    if existing or (out_dir / MANIFEST_NAME).exists():
        raise FileExistsError(f"{out_dir} already holds a merged dataset; choose an empty directory")

    episode_keys: Optional[List[str]] = None
    shared: Dict[str, np.ndarray] = {}
    library_paths: Optional[np.ndarray] = None
    carry: Optional[Dict[str, np.ndarray]] = None
    seen: set = set()
    n_in = 0
    n_out = 0
    n_files = 0

    def write(part: Dict[str, np.ndarray]) -> None:
        nonlocal n_out, n_files
        B = int(part[episode_keys[0]].shape[0])
        payload = dict(part)
        payload.update(shared)
        payload["library_paths"] = library_paths
        payload["format_readme"] = np.array(DATASET_LAYOUT_README, dtype=object)
        payload["layout_version"] = np.array(DATASET_LAYOUT_VERSION, dtype=object)
        payload["batch_size"] = np.array(B, dtype=np.int64)
        path = out_dir / dataset_file_name(n_files)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **payload)
        tmp.rename(path)
        n_out += B
        n_files += 1
        if verbose:
            print(f"[merge] wrote {path.name}: {B} episodes", flush=True)

    for shard_id, _run, _part, f in files:
        z = np.load(f, allow_pickle=True)
        B = int(z["batch_size"])
        if B == 0:
            continue
        keys = sorted(k for k in z.files if k not in FILE_LEVEL_KEYS)
        if episode_keys is None:
            episode_keys = keys
            shared = {k: z[k] for k in _SHARED_KEYS}
            library_paths = np.array([Path(str(p)).name for p in np.atleast_1d(z["library_paths"])], dtype=object)
        elif keys != episode_keys:
            raise ValueError(f"{f}: episode keys differ from the first file")
        for k in _SHARED_KEYS:
            if str(z[k]) != str(shared[k]):
                raise ValueError(f"{f}: {k}={z[k]} differs from {shared[k]} of the first file")
        if int(z["dataset_shard_id"]) != shard_id:
            raise ValueError(f"{f}: file name and dataset_shard_id={int(z['dataset_shard_id'])} disagree")
        cur = {k: z[k] for k in episode_keys}
        for k in episode_keys:
            if cur[k].shape[0] != B:
                raise ValueError(f"{f}: key {k} has leading size {cur[k].shape[0]}, batch_size is {B}")
        idx = [int(x) for x in cur["sequential_local_idx"]]
        dup = seen.intersection(idx)
        if dup or len(set(idx)) != len(idx):
            raise ValueError(f"{f}: library entries appear more than once: {sorted(dup)[:10]}")
        seen.update(idx)
        n_in += B
        if carry is not None:
            cur = {k: np.concatenate([carry[k], cur[k]], axis=0) for k in episode_keys}
        carry = cur
        while int(carry[episode_keys[0]].shape[0]) >= chunk:
            write({k: v[:chunk] for k, v in carry.items()})
            carry = {k: v[chunk:] for k, v in carry.items()}
    if carry is not None and int(carry[episode_keys[0]].shape[0]) > 0:
        write(carry)

    assert n_in == n_out, f"episode count changed in the merge: {n_in} -> {n_out}"
    abandoned = read_abandoned(raw_dirs)
    overlap = seen & abandoned
    if overlap:
        raise ValueError(f"entries both collected and abandoned: {sorted(overlap)[:10]}")
    return {"episodes": n_out, "files": n_files, "abandoned": len(abandoned), "shard_files": len(files)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", nargs="+", required=True, help="output directories of lac_datagen.generate")
    ap.add_argument("--out", required=True, help="directory of the merged dataset (must not hold one yet)")
    ap.add_argument("--chunk", type=int, default=500, help="episodes per file (default 500)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    raw_dirs = [Path(d).resolve() for d in args.raw]
    for d in raw_dirs:
        if not d.is_dir():
            raise NotADirectoryError(d)
    out_dir = Path(args.out).resolve()
    counts = merge(raw_dirs, out_dir, chunk=int(args.chunk), verbose=not args.quiet)
    total = counts["episodes"] + counts["abandoned"]
    print(
        f"[merge] {counts['shard_files']} shard files -> {counts['files']} files, {counts['episodes']} episodes; "
        f"abandoned entries: {counts['abandoned']} "
        f"(collected {counts['episodes'] / max(total, 1):.1%} of the processed entries)"
    )
    m = write_manifest(out_dir, verbose=False)
    print_summary(out_dir.name, m)
    print(f"[merge] wrote {out_dir / MANIFEST_NAME}")


if __name__ == "__main__":
    main()
