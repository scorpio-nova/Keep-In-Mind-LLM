#!/usr/bin/env python3
"""Combine sharded Jacobian lens fits into one lens per arm.

``JacobianLens.merge`` weights each shard by its context count, so shards of
unequal size combine correctly.

Run as a module so the package resolves without a path hack::

    python -m jlens.merge --dir outputs/jlens

Project-original (MIT); not part of the vendored Apache-2.0 upstream. See
NOTICE.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from jlens.lens import JacobianLens

#: Repository root, so ``--dir`` has a useful default from any cwd.
ROOT = Path(__file__).resolve().parents[1]

SHARD_RE = re.compile(r"^(?P<stem>.+?)_shard\d+of\d+$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "outputs/jlens"))
    args = ap.parse_args()

    d = Path(args.dir)
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(d.glob("*_shard*of*.pt")):
        m = SHARD_RE.match(p.stem)
        if m:
            groups[m.group("stem")].append(p)

    if not groups:
        print(f"[merge] no sharded lenses in {d}")
        return

    for stem, paths in groups.items():
        lenses = [JacobianLens.load(str(p)) for p in paths]
        merged = JacobianLens.merge(lenses)
        out = d / f"{stem}.pt"
        merged.save(str(out))

        metas = []
        for p in paths:
            j = p.with_suffix(".json")
            if j.exists():
                metas.append(json.loads(j.read_text(encoding="utf-8")))
        if metas:
            combined = dict(metas[0])
            combined["shard"] = "merged"
            combined["n_contexts"] = merged.n_prompts
            combined["merged_from"] = [p.name for p in paths]
            (d / f"{stem}.json").write_text(
                json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        print(f"[merge] {len(paths)} shards -> {out}  {merged}")


if __name__ == "__main__":
    main()
