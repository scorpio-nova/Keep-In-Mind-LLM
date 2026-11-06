from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = 1
EPISODES_JSONL = "episodes.jsonl"
TERMINAL_STATUSES = {
    "complete",
    "generation_error",
    "incomplete_generation",
    "initialization_failed",
    "output_dead_loop",
}


def model_dir_name(model_id: str) -> str:
    return model_id.replace("/", "_")


def _model_matches(model_id: str, model_filter: str | None) -> bool:
    if model_filter is None:
        return True
    return model_id == model_filter or model_dir_name(model_id) == model_dir_name(model_filter)


def compact_path(root: Path | str, model_id: str) -> Path:
    return Path(root) / model_dir_name(model_id) / EPISODES_JSONL


def legacy_episode_dir(root: Path | str, model_id: str, episode_id: str) -> Path:
    return Path(root) / model_dir_name(model_id) / episode_id


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    os.replace(tmp, path)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def episode_source_sha256(meta: dict, turns: list[dict], status: dict | None = None) -> str:
    parts = [canonical_bytes(meta), canonical_bytes(turns), canonical_bytes(status or {})]
    return hashlib.sha256(b"\0".join(parts)).hexdigest()


def _storage_mode(mode: str | None = None) -> str:
    selected = (mode or os.environ.get("PRSC_TRAJECTORY_STORAGE") or "compact").lower()
    if selected not in {"compact", "legacy", "both"}:
        raise ValueError("PRSC_TRAJECTORY_STORAGE must be compact, legacy, or both")
    return selected


def _append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    line = json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with path.open("a") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())


def write_episode_record(
    root: Path | str,
    model_id: str,
    episode_id: str,
    meta: dict,
    turns: list[dict],
    status: dict | None = None,
    *,
    mode: str | None = None,
) -> Path:
    """Persist one complete episode snapshot.

    The compact format is append-only: each update writes one JSONL record and the
    reader takes the latest record for each episode. This keeps concurrent
    workers simple while replacing thousands of tiny per-episode JSON files with
    one shard per model.
    """
    root = Path(root)
    selected = _storage_mode(mode)
    status = status or {}
    if selected in {"compact", "both"}:
        record = {
            "schema_version": SCHEMA_VERSION,
            "record_type": "episode",
            "updated_at": time.time(),
            "episode_id": episode_id,
            "model_id": model_id,
            "meta": meta,
            "turns": turns,
            "status": status,
        }
        record["source_sha256"] = episode_source_sha256(meta, turns, status)
        _append_jsonl(compact_path(root, model_id), record)
    if selected in {"legacy", "both"}:
        path = legacy_episode_dir(root, model_id, episode_id)
        atomic_json(path / "meta.json", meta)
        atomic_json(path / "turns.json", turns)
        if status:
            atomic_json(path / "status.json", status)
        return path
    return compact_path(root, model_id)


def _load_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _normalise_record(record: dict, source_path: Path, source_index: int | None) -> dict | None:
    meta = record.get("meta")
    turns = record.get("turns")
    if not isinstance(meta, dict) or not isinstance(turns, list):
        return None
    status = record.get("status") or {}
    if isinstance(status, str):
        status = {"status": status}
    if not isinstance(status, dict):
        status = {}
    model_id = str(record.get("model_id") or meta.get("model_id") or source_path.parent.name)
    episode_id = str(record.get("episode_id") or meta.get("episode_id") or "")
    if not episode_id:
        return None
    source_hash = record.get("source_sha256") or episode_source_sha256(meta, turns, status)
    return {
        "episode_id": episode_id,
        "model_id": model_id,
        "meta": meta,
        "turns": turns,
        "status": status,
        "source_sha256": source_hash,
        "source_path": source_path,
        "source_index": source_index,
        "storage": "compact" if source_path.name == EPISODES_JSONL else "legacy",
    }


def _iter_compact_file(path: Path) -> Iterable[dict]:
    if not path.exists():
        return
    latest: dict[str, tuple[int, dict]] = {}
    with path.open() as stream:
        for line_no, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            normalised = _normalise_record(record, path, line_no)
            if normalised is None:
                continue
            latest[normalised["episode_id"]] = (line_no, normalised)
    for _line_no, record in sorted(latest.values(), key=lambda item: item[1]["episode_id"]):
        yield record


def _iter_legacy_records(root: Path) -> Iterable[dict]:
    if not root.exists():
        return
    for model_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for ep_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            meta_path = ep_dir / "meta.json"
            turns_path = ep_dir / "turns.json"
            if not meta_path.exists() or not turns_path.exists():
                continue
            meta = _load_json(meta_path)
            turns = _load_json(turns_path)
            status = _load_json(ep_dir / "status.json", {})
            if not isinstance(meta, dict) or not isinstance(turns, list):
                continue
            record = {
                "episode_id": meta.get("episode_id", ep_dir.name),
                "model_id": meta.get("model_id", model_dir.name),
                "meta": meta,
                "turns": turns,
                "status": status or {},
            }
            normalised = _normalise_record(record, ep_dir, None)
            if normalised is not None:
                yield normalised


def iter_episode_records(
    root: Path | str,
    model_filter: str | None = None,
    *,
    include_legacy: bool = True,
) -> Iterable[dict]:
    root = Path(root)
    if not root.exists():
        return
    seen: set[tuple[str, str]] = set()
    compact_files: list[Path]
    if model_filter:
        candidates = {
            root / model_filter / EPISODES_JSONL,
            compact_path(root, model_filter),
        }
        compact_files = sorted(p for p in candidates if p.exists())
    else:
        compact_files = sorted(root.glob(f"*/{EPISODES_JSONL}"))
    for path in compact_files:
        for record in _iter_compact_file(path):
            if not _model_matches(record["model_id"], model_filter):
                continue
            seen.add((record["model_id"], record["episode_id"]))
            yield record
    if not include_legacy:
        return
    for record in _iter_legacy_records(root):
        if not _model_matches(record["model_id"], model_filter):
            continue
        key = (record["model_id"], record["episode_id"])
        if key in seen:
            continue
        yield record


def read_episode_record(
    root: Path | str,
    model_id: str,
    episode_id: str,
    *,
    include_legacy: bool = True,
) -> dict | None:
    for record in iter_episode_records(root, model_id, include_legacy=include_legacy):
        if record["episode_id"] == episode_id:
            return record
    return None


def episode_status(root: Path | str, model_id: str, episode_id: str) -> str | None:
    record = read_episode_record(root, model_id, episode_id)
    if record is None:
        return None
    status = record.get("status") or {}
    return status.get("status") if isinstance(status, dict) else None
