"""Generate a dataset: one episode per contact-library entry.

The library is traversed in order. Shard ``s`` of ``num_shards`` handles the entries
``s, s + num_shards, s + 2 * num_shards, ...``, so every shard spans the whole library and
shards can run on any number of processes and machines. For each entry up to
``--max_seeds_per_entry`` attempts are made, each with its own random stream; the first
accepted attempt is kept, and an entry with no accepted attempt is abandoned.

The random stream of an attempt is ``SeedSequence([seed, shard_id, k * max_seeds + i])`` for
entry ``k`` and attempt ``i``, so the output does not depend on how shards are distributed over
processes, and any episode can be regenerated on its own (``python -m lac_datagen.replay``).

Output of a shard, in ``--out_dir``:

* ``episodes_shard<id>_part<n>.npz``  accepted episodes, ``--chunk_episodes`` per file;
* ``abandoned_shard<id>.txt``         abandoned entries.

Examples::

    # all shards on this machine, 16 processes
    python -m lac_datagen.generate --robot g1_23dof --mode force \\
        --library $LAC_DATA/g1_23dof/contact_library/omomo_force.npz \\
                  $LAC_DATA/g1_23dof/contact_library/interx_force.npz \\
        --out_dir $LAC_DATA/g1_23dof/dataset/force_raw --parallel_workers 16

    # one of four machines with 92 processes each: shards 92..183 of 368
    python -m lac_datagen.generate ... --parallel_workers 92 --shard_offset 92 --total_shards 368

    # part of a library: 1000 of 11307 shards, spread over the library, 16 processes at a time
    python -m lac_datagen.generate ... --total_shards 11307 --shards 0:10000:10 --parallel_workers 16

Shards given with ``--shards`` are queued and run ``--parallel_workers`` at a time. Since the
random stream of an attempt contains the shard id, a dataset is reproduced exactly only with the
same ``--total_shards`` (and seed), on however many processes or machines.

Run :mod:`lac_datagen.merge` on the output directory afterwards.
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Optional, Tuple

import numpy as np

from .contact_library import ContactLibrary, open_library
from .layout import (
    SHARD_LAYOUT_README,
    SHARD_LAYOUT_VERSION,
    abandoned_file_name,
    shard_file_glob,
    shard_file_name,
)
from .robot_model import RobotModel
from .solver import MODES, SolverConfig, solve_entry


def stack_episodes(episodes: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Stack episode dictionaries along a new leading axis."""
    if not episodes:
        raise ValueError("stack_episodes: empty episode list")
    T = int(episodes[0]["n_frames"])
    for ep in episodes:
        if int(ep["n_frames"]) != T:
            raise ValueError(f"all episodes of a file must have the same length; got {T} and {int(ep['n_frames'])}")
    out: Dict[str, np.ndarray] = {}
    for k in list(episodes[0].keys()):
        if k == "format_readme":
            continue
        arrs = [np.asarray(ep[k]) for ep in episodes]
        if arrs[0].dtype == object:
            out[k] = np.array([a.item() if a.ndim == 0 else a for a in arrs], dtype=object)
        else:
            out[k] = np.stack(arrs, axis=0)
    out["format_readme"] = np.array(SHARD_LAYOUT_README, dtype=object)
    out["layout_version"] = np.array(SHARD_LAYOUT_VERSION, dtype=object)
    out["batch_size"] = np.array(len(episodes), dtype=np.int64)
    return out


def existing_shard_output(out_dir: str, shard_id: int) -> List[str]:
    """Names of the files an earlier run of this shard left in ``out_dir``."""
    out = Path(out_dir)
    names = sorted(f.name for f in out.glob(shard_file_glob(shard_id)))
    if (out / abandoned_file_name(shard_id)).exists():
        names.append(abandoned_file_name(shard_id))
    return names


def run_shard(
    *,
    robot: RobotModel,
    library: ContactLibrary,
    mode: str,
    out_dir: str,
    seed: int = 0,
    config: Optional[SolverConfig] = None,
    max_seeds_per_entry: int = 10,
    max_entries: int = 0,
    entry_indices: Optional[List[int]] = None,
    shard_id: int = 0,
    num_shards: int = 1,
    chunk_episodes: int = 100,
    compress: bool = True,
    verbose: bool = False,
    progress_every_entries: int = 50,
    skip_indices: Optional[set] = None,
) -> Tuple[int, int, int, int]:
    """Process one shard. Returns ``(collected, abandoned, total_attempts, files_written)``."""
    shard_id, num_shards = int(shard_id), int(num_shards)
    if not 0 <= shard_id < num_shards:
        raise ValueError(f"the shard id must be in [0, {num_shards}); got {shard_id}")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    # Never write into the output of an earlier run of this shard: its files would be replaced
    # one by one, and on a resumed run the entries they hold are not generated again.
    earlier = existing_shard_output(out_dir, shard_id)
    if earlier:
        raise FileExistsError(
            f"{out_dir} already holds output of shard {shard_id} ({earlier[0]}). Use a new output "
            "directory; to resume an interrupted run see lac_datagen.skiplist"
        )
    base_seed = int(seed)
    max_seeds = int(max_seeds_per_entry)

    total_entries = len(library)
    if entry_indices:
        # Only the listed entries. Each stays in its own shard, so it gets the random streams
        # it has in a run over the whole library.
        listed = [int(k) for k in entry_indices]
        outside = [k for k in listed if not 0 <= k < total_entries]
        if outside or len(set(listed)) != len(listed):
            raise ValueError(
                f"the listed entries must be distinct and in [0, {total_entries}); "
                f"got {len(listed)} entries, {len(outside)} of them outside"
            )
        my_entries = [k for k in listed if k % num_shards == shard_id]
        slice_mode = f"explicit ({len(listed)} in total)"
    else:
        my_entries = list(range(shard_id, total_entries, num_shards))
        slice_mode = "interleave"
    full_slice_size = len(my_entries)
    if int(max_entries) > 0 and len(my_entries) > int(max_entries):
        my_entries = my_entries[: int(max_entries)]

    # Resume: leave out entries that were already processed.
    if skip_indices:
        n_before = len(my_entries)
        my_entries = [k for k in my_entries if k not in skip_indices]
        print(
            f"[generate] shard={shard_id}: skipping {n_before - len(my_entries):,} entries "
            f"(remaining {len(my_entries):,}/{n_before:,})",
            flush=True,
        )

    if mode == "couple":
        # In couple mode a loaded force point that takes no couple (robot.couple_slots) stays
        # without load, and the drive gate then rejects every attempt. A couple library must
        # not hold such entries: stop before solving instead of abandoning them one by one.
        no_couple = ~np.asarray(robot.couple_enabled, dtype=bool)
        bad = [k for k in my_entries if np.any(np.asarray(library.get(k)["active_mask"], dtype=bool) & no_couple)]
        if bad:
            raise ValueError(
                f"shard {shard_id}: {len(bad)} of {len(my_entries)} entries have a loaded force point "
                f"that takes no couple (first: library index {bad[0]}). Build the couple library from "
                "entries whose loaded force points are all couple slots of the robot"
            )

    print(
        f"[generate] shard={shard_id}/{num_shards} mode={mode} library_entries={total_entries:,} "
        f"my_entries={len(my_entries):,}/{full_slice_size:,} ({slice_mode}) "
        f"max_seeds_per_entry={max_seeds}",
        flush=True,
    )

    buffer: List[Dict[str, np.ndarray]] = []
    abandoned: List[Tuple[int, int, str, int]] = []  # (k, entry_id, source_clip, source_frame)
    collected = 0
    total_attempts = 0
    part_idx = 0
    t0 = time.time()
    chunk = max(1, int(chunk_episodes))
    log = print if verbose else None

    def flush() -> None:
        nonlocal part_idx
        if not buffer:
            return
        stacked = stack_episodes(buffer)
        stacked["dataset_shard_id"] = np.array(int(shard_id), dtype=np.int64)
        stacked["num_shards"] = np.array(int(num_shards), dtype=np.int64)
        stacked["omomo_filter"] = np.array(library.filter_name, dtype=object)
        stacked["library_path"] = np.array(";".join(library.library_paths), dtype=object)
        stacked["library_paths"] = np.array(list(library.library_paths), dtype=object)
        stacked["max_seeds_per_entry"] = np.array(max_seeds, dtype=np.int64)
        path = Path(out_dir) / shard_file_name(shard_id, part_idx)
        tmp = path.with_suffix(".tmp.npz")
        if compress:
            np.savez_compressed(tmp, **stacked)
        else:
            np.savez(tmp, **stacked)
        tmp.rename(path)
        part_idx += 1
        buffer.clear()

    def write_abandoned_log() -> None:
        if not abandoned:
            return
        log_path = Path(out_dir) / abandoned_file_name(shard_id)
        with open(log_path, "w") as f:
            f.write("# local_idx\tentry_id\tsource_clip\tsource_frame\n")
            for k_, eid, clip, frame in abandoned:
                f.write(f"{k_}\t{eid}\t{clip}\t{frame}\n")

    # On SIGTERM / SIGINT (e.g. a preempted cloud instance) the entry in progress is given up at
    # the next attempt boundary and left unrecorded, so that a resumed run processes it again;
    # everything finished so far is written out before the shard exits.
    stop = {"hit": False}

    def _on_signal(signum, frame):  # noqa: ARG001
        stop["hit"] = True

    try:
        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)
    except (ValueError, OSError):
        pass  # not in the main thread

    for processed, k in enumerate(my_entries):
        entry = library.get(k)
        success = False
        aborted_by_signal = False
        for ik_seed in range(max_seeds):
            if stop["hit"]:
                aborted_by_signal = True
                break
            try:
                episode = solve_entry(
                    robot,
                    entry,
                    mode=mode,
                    seed=base_seed,
                    shard_id=shard_id,
                    restart_index=k * max_seeds + ik_seed,
                    config=config,
                    layout="dataset",
                    filter_name=library.filter_name,
                    log=log,
                )
            except Exception:
                # Keep what is finished, say where it happened, and let the error through. The
                # entry is left unrecorded; a resumed run meets it again unless its library index
                # is added to the skip list.
                flush()
                write_abandoned_log()
                print(
                    f"[generate] shard={shard_id} error at library index {k}, attempt {ik_seed}; "
                    f"{collected} episodes of this shard are written",
                    file=sys.stderr, flush=True,
                )
                raise
            total_attempts += 1
            if episode is not None:
                episode["ik_seed_used"] = np.array(int(ik_seed), dtype=np.int32)
                episode["sequential_local_idx"] = np.array(int(k), dtype=np.int64)
                buffer.append(episode)
                collected += 1
                success = True
                if len(buffer) >= chunk:
                    flush()
                break
        if not success and not aborted_by_signal:
            abandoned.append((k, int(entry["entry_id"]), str(entry["source_clip"]), int(entry["source_frame"])))
            print(
                f"[generate] shard={shard_id} abandoned k={k} entry_id={entry['entry_id']} "
                f"source={entry['source_clip']}/frame={entry['source_frame']} ({max_seeds} attempts failed)",
                flush=True,
            )
        if int(progress_every_entries) > 0 and ((processed + 1) % int(progress_every_entries) == 0):
            elapsed = max(1e-9, time.time() - t0)
            rate = (processed + 1) / elapsed
            eta = (len(my_entries) - (processed + 1)) / max(rate, 1e-9)
            print(
                f"[generate] shard={shard_id} processed={processed + 1}/{len(my_entries)} "
                f"collected={collected} abandoned={len(abandoned)} attempts={total_attempts} "
                f"rate={rate:.2f} entries/s eta={eta / 60:.1f} min",
                flush=True,
            )
        if stop["hit"]:
            flush()
            write_abandoned_log()
            print(
                f"[generate] shard={shard_id} stopped by signal: processed={processed + 1}/{len(my_entries)} "
                f"collected={collected} abandoned={len(abandoned)} files={part_idx}",
                flush=True,
            )
            return collected, len(abandoned), total_attempts, part_idx

    flush()
    write_abandoned_log()
    print(
        f"[generate] shard={shard_id} done: entries={len(my_entries)} collected={collected} "
        f"abandoned={len(abandoned)} attempts={total_attempts} files={part_idx}",
        flush=True,
    )
    return collected, len(abandoned), total_attempts, part_idx


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    # Options must be written out in full: the workers are started with this command line
    # minus the shard options, which are recognised by their full names.
    p = argparse.ArgumentParser(
        description="Generate compliance data (forces or pure couples) from contact libraries.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    p.add_argument("--robot", required=True, help="robot name, e.g. g1_23dof")
    p.add_argument("--mode", required=True, choices=MODES, help="kind of external load")
    p.add_argument("--library", nargs="+", required=True,
                   help="contact-library NPZ file(s); several files form one pool, indexed in the order given")
    p.add_argument("--out_dir", required=True, help="output directory")
    p.add_argument("--mjcf", default=None, help="robot MJCF (default: the model of the robot specification)")
    p.add_argument("--filter", default="any", dest="filter_name",
                   help="restrict the library to a contact pattern (any, hand_solo, arm_solo, torso_solo, ...)")
    p.add_argument("--seed", type=int, default=0, help="base random seed")
    p.add_argument("--max_seeds_per_entry", type=int, default=10, help="attempts per entry before it is abandoned")
    p.add_argument("--chunk_episodes", type=int, default=100,
                   help="episodes per output file; keep it small on preemptible machines")
    p.add_argument("--shard_id", type=int, default=0, help="shard to process (single-process mode)")
    p.add_argument("--num_shards", type=int, default=1, help="number of shards the library is split into")
    p.add_argument("--parallel_workers", type=int, default=1, metavar="W",
                   help="run W processes at a time, one shard each. Without --shards: shards "
                        "OFFSET..OFFSET+W-1 of TOTAL")
    p.add_argument("--shard_offset", type=int, default=0, metavar="OFFSET",
                   help="first shard of this machine (with --parallel_workers)")
    p.add_argument("--total_shards", type=int, default=0, metavar="TOTAL",
                   help="number of shards the library is split into, over all machines; 0 = --parallel_workers")
    p.add_argument("--shards", default="", metavar="SPEC",
                   help="shards to run, W at a time: START:STOP[:STEP] and/or single ids, comma-separated "
                        "(e.g. 0:1000 or 1000:11000:10 or 3,7,20:30). Needs --total_shards")
    p.add_argument("--max_entries", type=int, default=0, help="stop each shard after this many entries (0 = all)")
    p.add_argument("--entry_indices", default="",
                   help="comma-separated library indices: process only these entries. Each stays in "
                        "its own shard and keeps the random streams of a run over the whole library")
    p.add_argument("--skip_file", default="", metavar="JSON",
                   help="JSON list of library indices to skip (resume; see lac_datagen.skiplist)")
    p.add_argument("--no_compress", dest="compress", action="store_false", help="write uncompressed NPZ files")
    p.add_argument("--progress_every_entries", type=int, default=50, help="progress line every N entries (0 = off)")
    p.add_argument("--verbose", action="store_true", help="print the progress of every attempt")
    return p.parse_args(argv)


_PARENT_ONLY_ARGS = ("--parallel_workers", "--shard_id", "--num_shards", "--shard_offset", "--total_shards", "--shards")


def _child_argv(argv: List[str]) -> List[str]:
    """Command line of a worker: the parent's without the shard arguments."""
    out: List[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in _PARENT_ONLY_ARGS:
            i += 2
            continue
        if any(a.startswith(name + "=") for name in _PARENT_ONLY_ARGS):
            i += 1
            continue
        out.append(a)
        i += 1
    return out


def parse_shards(spec: str) -> List[int]:
    """Shard ids of ``START:STOP[:STEP]`` ranges and single ids, comma-separated, in the order given."""
    ids: List[int] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            parts = [int(x) for x in item.split(":")]
            if len(parts) not in (2, 3):
                raise ValueError(f"bad shard range {item!r}; use START:STOP or START:STOP:STEP")
            ids.extend(range(*parts))
        else:
            ids.append(int(item))
    if len(set(ids)) != len(ids):
        raise ValueError("--shards lists a shard more than once")
    return ids


def _launch_workers(
    shard_ids: List[int], num_workers: int, total_shards: int, out_dir: str, argv: List[str]
) -> None:
    """Run one process per shard, at most ``num_workers`` at a time, and wait for them."""
    if not shard_ids:
        _usage_error("no shard to run")
    if min(shard_ids) < 0 or max(shard_ids) >= total_shards:
        _usage_error(f"shard ids must be in [0, {total_shards}); got {min(shard_ids)}..{max(shard_ids)}")
    taken = [sid for sid in shard_ids if existing_shard_output(out_dir, sid)]
    if taken:
        _usage_error(
            f"{out_dir} already holds output of {len(taken)} of the shards to run (first: shard {taken[0]}). "
            "Use a new output directory; to resume an interrupted run see lac_datagen.skiplist"
        )
    base_argv = _child_argv(argv)
    pending = list(shard_ids)
    running: Dict[int, subprocess.Popen] = {}
    stop_signum = {"v": 0}

    def handler(signum: int, frame: Any) -> None:  # noqa: ARG001
        # Only forward the signal. The workers write out what they have and exit; the loop
        # below then sees them finish. Shards that have not started are not started.
        stop_signum["v"] = signum
        print(f"[generate] signal {signum}: forwarding to {len(running)} worker(s)", file=sys.stderr, flush=True)
        for proc in list(running.values()):
            if proc.poll() is None:
                proc.terminate()

    old_int = signal.signal(signal.SIGINT, handler)
    old_term = signal.signal(signal.SIGTERM, handler)
    print(
        f"[generate] {len(shard_ids)} shard(s) of {total_shards} to run, {num_workers} at a time: "
        f"{shard_ids[0]}..{shard_ids[-1]}",
        flush=True,
    )
    codes: List[int] = []
    n_started = 0
    try:
        while running or (pending and not stop_signum["v"]):
            while pending and len(running) < num_workers and not stop_signum["v"]:
                sid = pending.pop(0)
                cmd = [sys.executable, "-m", "lac_datagen.generate"] + base_argv + [
                    "--shard_id", str(sid), "--num_shards", str(total_shards),
                ]
                running[sid] = subprocess.Popen(cmd)
                n_started += 1
            finished = [sid for sid, proc in running.items() if proc.poll() is not None]
            if not finished:
                time.sleep(0.2)
                continue
            for sid in finished:
                codes.append(running.pop(sid).returncode)
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)

    if stop_signum["v"]:
        print(f"[generate] stopped by signal: {n_started} of {len(shard_ids)} shards were started", flush=True)
        sys.exit(130 if stop_signum["v"] == signal.SIGINT else 128 + stop_signum["v"])
    failed = [c for c in codes if c != 0]
    print(
        f"[generate] {len(shard_ids)} shard(s) finished" + (f", {len(failed)} of them with an error" if failed else ""),
        flush=True,
    )
    sys.exit(failed[0] if failed else 0)


def _usage_error(message: str) -> NoReturn:
    print(f"[generate] error: {message}", file=sys.stderr, flush=True)
    sys.exit(2)


def main(argv: Optional[List[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    workers = int(args.parallel_workers)
    if workers < 1:
        _usage_error("--parallel_workers must be >= 1")
    one_shard_given = int(args.shard_id) != 0 or int(args.num_shards) != 1
    if one_shard_given and (args.shards or workers > 1 or int(args.total_shards) > 0):
        _usage_error(
            "--shard_id/--num_shards select one shard for one process; with --parallel_workers, "
            "--shards or --total_shards the shards are given by those options"
        )
    if args.shards:
        if int(args.total_shards) < 1:
            _usage_error("--shards needs --total_shards")
        try:
            shard_ids = parse_shards(args.shards)
        except ValueError as e:
            _usage_error(str(e))
        _launch_workers(shard_ids, workers, int(args.total_shards), args.out_dir, argv)
        return
    if workers > 1:
        total = int(args.total_shards) if int(args.total_shards) > 0 else workers
        _launch_workers(
            [int(args.shard_offset) + i for i in range(workers)], workers, total, args.out_dir, argv
        )
        return

    if int(args.total_shards) > 0:
        # A single worker of a multi-machine split: shard OFFSET of TOTAL.
        args.shard_id = int(args.shard_offset)
        args.num_shards = int(args.total_shards)

    robot = RobotModel(args.robot, args.mjcf)
    library = open_library(robot, args.library, args.filter_name)
    print(
        f"[generate] robot={robot.spec.name} model={robot.mjcf_path} libraries={list(library.library_paths)} "
        f"filter={args.filter_name!r} entries={len(library)}/{library.num_total_entries}",
        flush=True,
    )

    entry_indices: Optional[List[int]] = None
    if args.entry_indices:
        entry_indices = [int(x.strip()) for x in args.entry_indices.split(",") if x.strip()]
    skip_indices: Optional[set] = None
    if args.skip_file:
        with open(args.skip_file) as f:
            skip_indices = set(int(x) for x in json.load(f))
        print(f"[generate] skip file {args.skip_file}: {len(skip_indices):,} entries", flush=True)

    run_shard(
        robot=robot,
        library=library,
        mode=args.mode,
        out_dir=args.out_dir,
        seed=args.seed,
        max_seeds_per_entry=int(args.max_seeds_per_entry),
        max_entries=int(args.max_entries),
        entry_indices=entry_indices,
        shard_id=int(args.shard_id),
        num_shards=int(args.num_shards),
        chunk_episodes=int(args.chunk_episodes),
        compress=bool(args.compress),
        verbose=bool(args.verbose),
        progress_every_entries=int(args.progress_every_entries),
        skip_indices=skip_indices,
    )


if __name__ == "__main__":
    main()
