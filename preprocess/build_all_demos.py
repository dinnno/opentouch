#!/usr/bin/env python3
"""
Batch script to generate combined.mp4 for sampled demos across all HDF5 files.

Usage:
    # Sample 1 demo per HDF5 file (default)
    python build_all_demos.py --data-dir /media/ailab/SSD3/opentouch_data/data

    # Sample N demos per HDF5 file
    python build_all_demos.py --data-dir /media/ailab/SSD3/opentouch_data/data --per-file 3
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import h5py

from build_demo import DemoPipeline, PipelineConfig


def get_sampled_tasks(
    data_dir: Path, output_dir: Path, per_file: int, seed: int = 42
) -> list[tuple[Path, str, Path]]:
    """Sample `per_file` demos from each HDF5 file."""
    rng = random.Random(seed)
    tasks = []
    for hdf5_path in sorted(data_dir.glob("*.hdf5")):
        with h5py.File(hdf5_path, "r") as f:
            if "data" not in f:
                continue
            demos = sorted(f["data"].keys())
            sampled = rng.sample(demos, min(per_file, len(demos)))
            for demo_id in sampled:
                out = output_dir / hdf5_path.stem / demo_id
                tasks.append((hdf5_path, demo_id, out))
    return tasks


def process_demo(args: tuple[Path, str, Path]) -> tuple[str, bool, str]:
    """Process a single demo. Returns (name, success, message)."""
    hdf5_path, demo_id, output_path = args
    name = f"{hdf5_path.stem}/{demo_id}"

    combined = output_path / "combined.mp4"
    if combined.exists():
        return (name, True, "skipped (exists)")

    config = PipelineConfig(
        hdf5path=hdf5_path,
        demoid=demo_id,
        outputdir=output_path,
    )

    try:
        pipeline = DemoPipeline(config)
        pipeline.run()
        return (name, True, "done")
    except Exception as exc:
        return (name, False, str(exc))


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch generate combined.mp4 for all demos")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/media/ailab/SSD3/opentouch_data/data"),
        help="Directory containing HDF5 files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output root directory (default: same as data-dir)",
    )
    parser.add_argument("--per-file", type=int, default=1, help="Number of demos to sample per HDF5 file")
    parser.add_argument("--limit", type=int, default=None, help="Stop after N successful generations")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    args = parser.parse_args()

    output_dir = args.output_dir or args.data_dir

    print(f"Scanning {args.data_dir} ...")
    tasks = get_sampled_tasks(args.data_dir, output_dir, args.per_file, args.seed)
    print(f"Sampled {len(tasks)} demos ({args.per_file} per file)")

    if not tasks:
        print("Nothing to process.")
        return 0

    t0 = time.time()
    success, fail, skip = 0, 0, 0

    for i, task in enumerate(tasks, 1):
        name, ok, msg = process_demo(task)
        if msg.startswith("skipped"):
            skip += 1
        elif ok:
            success += 1
        else:
            fail += 1
        print(f"[{i}/{len(tasks)}] {name}: {msg}", flush=True)
        if args.limit and success >= args.limit:
            print(f"Reached limit of {args.limit} successful generations, stopping.")
            break

    elapsed = time.time() - t0
    print(f"\nFinished in {elapsed:.0f}s — success: {success}, skipped: {skip}, failed: {fail}")
    return 1 if fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
