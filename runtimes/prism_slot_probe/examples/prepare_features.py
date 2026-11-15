"""Compute answer-pre W4 means from user-supplied block-35 hidden NPY caches."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

from prism_slot_probe import window_means


def prepare_split(queries_path, hidden_index, index_directory, output, *, hidden_size=5120):
    """Keep query order while reading each call once; never include the answer."""
    queries_path, output = Path(queries_path), Path(output)
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for i, query in enumerate(queries):
        groups[query["call_id"]].append(i)
    missing = sorted(set(groups) - set(hidden_index))
    if missing:
        raise ValueError(f"Missing hidden cache for {len(missing)} calls; first: {missing[0]}")
    output.mkdir(parents=True, exist_ok=False)
    means = np.lib.format.open_memmap(output / "means.npy", mode="w+", dtype=np.float64,
                                     shape=(len(queries), hidden_size))
    try:
        for call_id, indices in groups.items():
            record = hidden_index[call_id]
            path = Path(record["path"])
            if not path.is_absolute():
                path = Path(index_directory) / path
            hidden = np.load(path, mmap_mode="r", allow_pickle=False)
            if not isinstance(hidden, np.ndarray):
                hidden.close()
                raise ValueError(f"{call_id}: expected a single NPY hidden sequence")
            if hidden.ndim != 2 or hidden.shape[1] != hidden_size:
                raise ValueError(f"{call_id}: expected [T,{hidden_size}] block-35 hidden states")
            positions = [queries[i]["answer_position"] for i in indices]
            means[indices] = window_means(hidden, positions, window_size=4,
                                          hidden_offset=record.get("hidden_offset", 0))
        means.flush()
    finally:
        del means
    shutil.copyfile(queries_path, output / "queries.json")
    return len(queries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True,
                        choices=["original/1d", "original/2d",
                                 "positive_control/1d", "positive_control/2d"])
    parser.add_argument("--hidden-index", type=Path, required=True,
                        help="JSON object: call_id -> {path: hidden.npy, hidden_offset: 0}")
    parser.add_argument("--output", type=Path, required=True, help="New prepared-data directory")
    parser.add_argument("--split", choices=("all", "train", "validation", "test"), default="all",
                        help="Prepare only test for direct evaluation, or all splits for training")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "data" / args.dataset
    index_path = args.hidden_index.resolve()
    hidden_index = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(hidden_index, dict):
        parser.error("--hidden-index must contain a JSON object keyed by call_id")
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        counts = {}
        splits = ("train", "validation", "test") if args.split == "all" else (args.split,)
        for split in splits:
            counts[split] = prepare_split(root / split / "queries.json", hidden_index,
                                          index_path.parent, args.output / split)
        metadata = dict(dataset=args.dataset, layer=35, window_size=4,
                        hidden_size=5120, dtype="float64", counts=counts)
        (args.output / "features.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(args.output)
        raise
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
