"""Long-horizon bounded storage, lossless binary-array checkpoint codec, and crash-safe metric streams (V4.0-alpha P0)."""

from __future__ import annotations

import base64
import copy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any
import zlib
import numpy as np


COMPACT_STATE_FORMAT = "evoworld_compact_v1"
_STORAGE_CONFIG_FIELDS = frozenset(
    {
        "enabled",
        "max_rolling_checkpoints",
        "archival_interval_ticks",
        "compact_codec",
        "max_in_memory_history",
        "max_in_memory_dead_records",
        "max_in_memory_events",
        "metric_log_interval_ticks",
    }
)


def _require_strict_int_val(val: Any, label: str, *, min_val: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{label} must be an integer, got {type(val).__name__}")
    if val < min_val:
        raise ValueError(f"{label} must be >= {min_val}, got {val}")
    return int(val)


@dataclass(frozen=True, slots=True)
class LongHorizonStorageConfig:
    """Bounded checkpoint retention, compact serialization, and append-only metric logging settings."""

    enabled: bool = False
    max_rolling_checkpoints: int = 3
    archival_interval_ticks: int = 1000
    compact_codec: bool = True
    max_in_memory_history: int = 600
    max_in_memory_dead_records: int = 800
    max_in_memory_events: int = 250
    metric_log_interval_ticks: int = 20

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("LongHorizonStorageConfig.enabled must be bool")
        if not isinstance(self.compact_codec, bool):
            raise ValueError("LongHorizonStorageConfig.compact_codec must be bool")
        _require_strict_int_val(self.max_rolling_checkpoints, "max_rolling_checkpoints", min_val=1)
        _require_strict_int_val(self.archival_interval_ticks, "archival_interval_ticks", min_val=0)
        _require_strict_int_val(self.max_in_memory_history, "max_in_memory_history", min_val=1)
        _require_strict_int_val(self.max_in_memory_dead_records, "max_in_memory_dead_records", min_val=0)
        _require_strict_int_val(self.max_in_memory_events, "max_in_memory_events", min_val=0)
        _require_strict_int_val(self.metric_log_interval_ticks, "metric_log_interval_ticks", min_val=1)

    @classmethod
    def from_dict(cls, data: Any) -> "LongHorizonStorageConfig":
        """Strictly parse and validate a LongHorizonStorageConfig mapping (rejects unknown keys/invalid types)."""
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            raise ValueError("storage_config must be a JSON object")
        extra = set(data.keys()) - _STORAGE_CONFIG_FIELDS
        if extra:
            raise ValueError(f"Unknown LongHorizonStorageConfig field(s): {sorted(extra)}")
        return cls(
            enabled=data.get("enabled", False),
            max_rolling_checkpoints=data.get("max_rolling_checkpoints", 3),
            archival_interval_ticks=data.get("archival_interval_ticks", 1000),
            compact_codec=data.get("compact_codec", True),
            max_in_memory_history=data.get("max_in_memory_history", 600),
            max_in_memory_dead_records=data.get("max_in_memory_dead_records", 800),
            max_in_memory_events=data.get("max_in_memory_events", 250),
            metric_log_interval_ticks=data.get("metric_log_interval_ticks", 20),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "max_rolling_checkpoints": self.max_rolling_checkpoints,
            "archival_interval_ticks": self.archival_interval_ticks,
            "compact_codec": self.compact_codec,
            "max_in_memory_history": self.max_in_memory_history,
            "max_in_memory_dead_records": self.max_in_memory_dead_records,
            "max_in_memory_events": self.max_in_memory_events,
            "metric_log_interval_ticks": self.metric_log_interval_ticks,
        }


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _b64_encode_array(arr: np.ndarray) -> dict[str, Any]:
    raw_bytes = np.ascontiguousarray(arr).tobytes()
    return {
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
        "b64": base64.b64encode(raw_bytes).decode("ascii"),
    }


def _b64_decode_array(desc: dict[str, Any]) -> np.ndarray:
    if not isinstance(desc, dict) or "b64" not in desc or "dtype" not in desc or "shape" not in desc:
        raise ValueError("Malformed compact packed array descriptor")
    buf = base64.b64decode(str(desc["b64"]).encode("ascii"), validate=True)
    dt = np.dtype(str(desc["dtype"]))
    shape_raw = desc["shape"]
    if not isinstance(shape_raw, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape_raw):
        raise ValueError(f"Malformed compact packed array shape: {shape_raw!r}")
    shape = tuple(int(d) for d in shape_raw)
    arr = np.frombuffer(buf, dtype=dt)
    return arr.reshape(shape).copy()


def _encode_genome_arrays_inplace(g: dict[str, Any]) -> None:
    nw = g.get("neural_weights")
    if isinstance(nw, list):
        arr = np.asarray(nw, dtype=np.float64)
        g["neural_weights"] = {"__packed__": "f64", **_b64_encode_array(arr)}
    nm = g.get("neural_mask")
    if isinstance(nm, list):
        is_int_list = len(nm) > 0 and all(type(v) is int for v in nm)
        arr_m = np.asarray(nm, dtype=np.float64)
        # Pack exact binary {0, 1} masks bit-tight while preserving int vs float JSON fidelity
        if arr_m.size > 0 and np.all((arr_m == 0.0) | (arr_m == 1.0)):
            bits = np.packbits(arr_m.astype(np.uint8))
            g["neural_mask"] = {
                "__packed__": "bitmask",
                "n": int(arr_m.size),
                "as_int": is_int_list,
                "b64": base64.b64encode(bits.tobytes()).decode("ascii"),
            }
        else:
            g["neural_mask"] = {"__packed__": "f64", **_b64_encode_array(arr_m)}


def _decode_genome_arrays_inplace(g: dict[str, Any]) -> None:
    nw = g.get("neural_weights")
    if isinstance(nw, dict) and nw.get("__packed__") == "f64":
        g["neural_weights"] = _b64_decode_array(nw).tolist()
    nm = g.get("neural_mask")
    if isinstance(nm, dict):
        kind = nm.get("__packed__")
        if kind == "bitmask":
            if "n" not in nm or "b64" not in nm:
                raise ValueError("Malformed compact neural_mask bitmask descriptor")
            n = int(nm["n"])
            if n < 0:
                raise ValueError(f"Invalid compact neural_mask length {n}")
            raw = base64.b64decode(str(nm["b64"]).encode("ascii"), validate=True)
            bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:n]
            if len(bits) != n:
                raise ValueError("Truncated compact neural_mask bitmask payload")
            dtype_out = np.int64 if nm.get("as_int") else np.float64
            g["neural_mask"] = bits.astype(dtype_out).tolist()
        elif kind == "f64":
            g["neural_mask"] = _b64_decode_array(nm).tolist()
        elif kind is not None:
            raise ValueError(f"Unsupported compact neural_mask encoding '{kind}'")


def _pack_genome_copy(g: dict[str, Any]) -> dict[str, Any]:
    out_g = dict(g)
    _encode_genome_arrays_inplace(out_g)
    return out_g


def _unpack_genome_copy(g: dict[str, Any]) -> dict[str, Any]:
    out_g = dict(g)
    _decode_genome_arrays_inplace(out_g)
    return out_g


def pack_compact_state(raw_state: dict[str, Any]) -> dict[str, Any]:
    """Losslessly pack dense float64/uint8 arrays into base64 binary blobs for compact checkpoints.

    Uses shallow structural copies rather than `copy.deepcopy` so serialization scales linearly
    without duplicating unrelated scalar lists. Guarantees `unpack(pack(raw)) == raw`.
    """
    packed = dict(raw_state)
    packed["__compact_format__"] = COMPACT_STATE_FORMAT

    env = raw_state.get("environment")
    if isinstance(env, dict):
        env_c = dict(env)
        if isinstance(env_c.get("terrain"), list):
            env_c["terrain"] = {"__packed__": "arr", **_b64_encode_array(np.asarray(env_c["terrain"], dtype=np.uint8))}
        for key in ("fertility", "local_temp_offset", "echo_field"):
            if isinstance(env_c.get(key), list):
                env_c[key] = {"__packed__": "arr", **_b64_encode_array(np.asarray(env_c[key], dtype=np.float64))}
        packed["environment"] = env_c

    if isinstance(raw_state.get("death_heatmap"), list):
        packed["death_heatmap"] = {
            "__packed__": "arr",
            **_b64_encode_array(np.asarray(raw_state["death_heatmap"], dtype=np.int32)),
        }

    for section in ("organisms", "dead_records"):
        items = raw_state.get(section)
        if isinstance(items, list):
            new_items: list[Any] = []
            for od in items:
                if isinstance(od, dict) and isinstance(od.get("genome"), dict):
                    od_c = dict(od)
                    od_c["genome"] = _pack_genome_copy(od["genome"])
                    new_items.append(od_c)
                else:
                    new_items.append(od)
            packed[section] = new_items

    arch = raw_state.get("generation_archive")
    if isinstance(arch, list):
        new_arch: list[Any] = []
        for rec in arch:
            if isinstance(rec, dict) and isinstance(rec.get("genome"), dict):
                rec_c = dict(rec)
                rec_c["genome"] = _pack_genome_copy(rec["genome"])
                new_arch.append(rec_c)
            else:
                new_arch.append(rec)
        packed["generation_archive"] = new_arch

    return packed


def unpack_compact_state(data: dict[str, Any]) -> dict[str, Any]:
    """Restore an exact raw_state dictionary from a `pack_compact_state` payload, rejecting unknown compact formats."""
    if not isinstance(data, dict):
        raise ValueError("Checkpoint state payload must be a JSON object")
    fmt = data.get("__compact_format__")
    if fmt is None:
        return data
    if fmt != COMPACT_STATE_FORMAT:
        raise ValueError(
            f"Unsupported compact checkpoint format '{fmt}'; expected '{COMPACT_STATE_FORMAT}'"
        )
    out = dict(data)
    out.pop("__compact_format__", None)

    env = data.get("environment")
    if isinstance(env, dict):
        env_c = dict(env)
        for key in ("terrain", "fertility", "local_temp_offset", "echo_field"):
            val = env_c.get(key)
            if isinstance(val, dict) and val.get("__packed__") == "arr":
                env_c[key] = _b64_decode_array(val).tolist()
        out["environment"] = env_c

    hm = data.get("death_heatmap")
    if isinstance(hm, dict) and hm.get("__packed__") == "arr":
        out["death_heatmap"] = _b64_decode_array(hm).tolist()

    for section in ("organisms", "dead_records"):
        items = data.get(section)
        if isinstance(items, list):
            new_items: list[Any] = []
            for od in items:
                if isinstance(od, dict) and isinstance(od.get("genome"), dict):
                    od_c = dict(od)
                    od_c["genome"] = _unpack_genome_copy(od["genome"])
                    new_items.append(od_c)
                else:
                    new_items.append(od)
            out[section] = new_items

    arch = data.get("generation_archive")
    if isinstance(arch, list):
        new_arch: list[Any] = []
        for rec in arch:
            if isinstance(rec, dict) and isinstance(rec.get("genome"), dict):
                rec_c = dict(rec)
                rec_c["genome"] = _unpack_genome_copy(rec["genome"])
                new_arch.append(rec_c)
            else:
                new_arch.append(rec)
        out["generation_archive"] = new_arch

    return out


class LongHorizonMetricLog:
    """Append-only, hash-verified JSONL scientific telemetry log with crash-resume truncation."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append_metric(self, record: dict[str, Any]) -> None:
        clean = {k: v for k, v in record.items() if k != "row_sha256"}
        clean["row_sha256"] = hashlib.sha256(
            json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        line = json.dumps(clean, separators=(",", ":")) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def read_verified(self, *, stop_on_corrupt_tail: bool = True) -> list[dict[str, Any]]:
        """Stream and checksum-verify metric JSONL records.

        - Incomplete non-parseable EOF fragments (broken JSON from interrupted crash writes) are
          tolerated only on the final non-empty line when ``stop_on_corrupt_tail=True``.
        - Complete JSON objects missing ``row_sha256`` or failing SHA-256 verification are ALWAYS
          rejected, even on the final line, preserving the original file intact.
        """
        if not self.path.exists():
            return []
        out: list[dict[str, Any]] = []
        pending_tail_err: Exception | None = None
        with open(self.path, "r", encoding="utf-8", errors="replace") as fh:
            for idx, raw_line in enumerate(fh):
                line = raw_line.strip()
                if not line:
                    continue
                if pending_tail_err is not None:
                    # Prior incomplete JSON fragment was not at EOF -> mid-file corruption
                    raise pending_tail_err
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    if stop_on_corrupt_tail:
                        pending_tail_err = ValueError(f"Incomplete/corrupt JSON fragment at metric log row {idx}: {exc}")
                        continue
                    raise ValueError(f"Corrupt JSON at metric log row {idx}: {exc}") from exc

                if not isinstance(obj, dict):
                    raise ValueError(f"Metric log row {idx} must be a JSON object")
                exp_sha = obj.get("row_sha256")
                clean = {k: v for k, v in obj.items() if k != "row_sha256"}
                got_sha = hashlib.sha256(
                    json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                if not isinstance(exp_sha, str) or got_sha != exp_sha:
                    raise ValueError(f"Metric log row {idx} complete-record checksum mismatch")
                out.append(obj)
        return out

    def reconcile_after_resume(self, max_valid_tick: int) -> int:
        """Streamingly validate and atomically retain only verified rows with tick <= max_valid_tick.

        Preserves the original file byte-for-byte if validation fails on any complete record or
        non-EOF corruption.
        """
        if not self.path.exists():
            return 0
        tmp = self.path.parent / f".{self.path.name}.{os.getpid()}.tmp"
        kept_count = 0
        pending_tail_err: Exception | None = None
        try:
            with (
                open(self.path, "r", encoding="utf-8", errors="replace") as src,
                open(tmp, "w", encoding="utf-8") as dst,
            ):
                for idx, raw_line in enumerate(src):
                    line = raw_line.strip()
                    if not line:
                        continue
                    if pending_tail_err is not None:
                        raise pending_tail_err
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        pending_tail_err = ValueError(
                            f"Incomplete/corrupt JSON fragment at metric log row {idx}: {exc}"
                        )
                        continue
                    if not isinstance(obj, dict):
                        raise ValueError(f"Metric log row {idx} must be a JSON object")
                    exp_sha = obj.get("row_sha256")
                    clean = {k: v for k, v in obj.items() if k != "row_sha256"}
                    got_sha = hashlib.sha256(
                        json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
                    ).hexdigest()
                    if not isinstance(exp_sha, str) or got_sha != exp_sha:
                        raise ValueError(f"Metric log row {idx} complete-record checksum mismatch")
                    if int(obj.get("tick", -1)) <= max_valid_tick:
                        dst.write(json.dumps(obj, separators=(",", ":")) + "\n")
                        kept_count += 1
                dst.flush()
                os.fsync(dst.fileno())
            os.replace(tmp, self.path)
            return kept_count
        except Exception:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            raise


class LongHorizonCheckpointStore:
    """Manages bounded rolling + permanent archival checkpoints with SHA-256 verification and replay coverage."""

    def __init__(
        self,
        root_dir: Path,
        storage_cfg: LongHorizonStorageConfig,
        *,
        max_replay_offset: int = 800,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.rolling_dir = self.root_dir / "rolling"
        self.archival_dir = self.root_dir / "archival"
        self.cfg = storage_cfg
        self.max_replay_offset = max(50, int(max_replay_offset))
        self.metric_log = LongHorizonMetricLog(self.root_dir / "metrics.jsonl")
        self.index_path = self.root_dir / "storage_index.json"

    def save_checkpoint(
        self,
        raw_state: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
        head_tick: int | None = None,
    ) -> dict[str, Any]:
        """Atomically persist a rolling checkpoint (and archival copy if on archival boundary) and prune stale rolling files."""
        tick = int(raw_state["tick"])
        canonical_sha = hashlib.sha256(
            json.dumps(raw_state, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        payload_state = pack_compact_state(raw_state) if self.cfg.compact_codec else raw_state
        envelope: dict[str, Any] = {
            "cp_store_format": "evoworld_lh_cp_v1",
            "tick": tick,
            "compact_codec": bool(self.cfg.compact_codec),
            "state_sha256": canonical_sha,
            "metadata": dict(metadata or {}),
            "state": payload_state,
        }
        envelope["envelope_sha256"] = hashlib.sha256(
            json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        blob = zlib.compress(json.dumps(envelope, separators=(",", ":")).encode("utf-8"), level=1)

        rolling_path = self.rolling_dir / f"cp_tick_{tick:08d}.ecp.zlib"
        _atomic_write_bytes(rolling_path, blob)

        archival_written = False
        if tick == 0 or (
            self.cfg.archival_interval_ticks > 0 and tick % self.cfg.archival_interval_ticks == 0
        ):
            arch_path = self.archival_dir / f"arch_tick_{tick:08d}.ecp.zlib"
            _atomic_write_bytes(arch_path, blob)
            archival_written = True

        # Prune oldest rolling checkpoints AFTER the new checkpoint is durably written
        rolling_files = sorted(self.rolling_dir.glob("cp_tick_*.ecp.zlib"))
        max_keep = max(1, int(self.cfg.max_rolling_checkpoints))
        while len(rolling_files) > max_keep:
            oldest = rolling_files.pop(0)
            try:
                oldest.unlink()
            except OSError:
                pass

        coverage = self.get_replay_coverage(
            head_tick=max(tick, int(head_tick or tick)),
            verify_files=False,
        )
        _atomic_write_text(
            self.index_path,
            json.dumps({"head_tick": coverage["head_tick"], "coverage": coverage}, indent=2),
        )
        return {
            "tick": tick,
            "bytes_written": len(blob),
            "state_sha256": canonical_sha,
            "archival_written": archival_written,
            "rolling_path": str(rolling_path),
            "coverage": coverage,
        }

    @staticmethod
    def _parse_tick_from_filename(path: Path) -> int:
        stem = path.name
        if not (stem.endswith(".ecp.zlib") and ("cp_tick_" in stem or "arch_tick_" in stem)):
            raise ValueError(f"Unrecognized long-horizon checkpoint filename '{path.name}'")
        base = stem[:-len(".ecp.zlib")]
        tick_str = base.split("_")[-1]
        if not tick_str.isdigit():
            raise ValueError(f"Invalid tick token in checkpoint filename '{path.name}'")
        return int(tick_str)

    def _load_and_verify_file(
        self,
        path: Path,
        *,
        expected_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        file_tick = self._parse_tick_from_filename(path)
        blob = path.read_bytes()
        envelope = json.loads(zlib.decompress(blob).decode("utf-8"))
        if not isinstance(envelope, dict) or envelope.get("cp_store_format") != "evoworld_lh_cp_v1":
            raise ValueError(f"Long-horizon checkpoint '{path.name}' invalid cp_store_format")
        exp_env = envelope.get("envelope_sha256")
        clean = {k: v for k, v in envelope.items() if k != "envelope_sha256"}
        got_env = hashlib.sha256(
            json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if not isinstance(exp_env, str) or got_env != exp_env:
            raise ValueError(f"Long-horizon checkpoint '{path.name}' envelope_sha256 mismatch")
        raw_state = unpack_compact_state(envelope["state"])
        got_state_sha = hashlib.sha256(
            json.dumps(raw_state, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if got_state_sha != envelope.get("state_sha256"):
            raise ValueError(f"Long-horizon checkpoint '{path.name}' state_sha256 mismatch")
        env_tick = int(envelope.get("tick", -1))
        state_tick = int(raw_state.get("tick", -2))
        if env_tick != file_tick or state_tick != env_tick or env_tick < 0:
            raise ValueError(
                f"Long-horizon checkpoint '{path.name}' tick mismatch: file={file_tick}, envelope={env_tick}, state={state_tick}"
            )
        meta = envelope.get("metadata", {})
        if not isinstance(meta, dict):
            raise ValueError(f"Long-horizon checkpoint '{path.name}' metadata must be an object")
        if expected_metadata:
            for mk, mv in expected_metadata.items():
                if meta.get(mk) != mv:
                    raise ValueError(
                        f"Long-horizon checkpoint '{path.name}' provenance mismatch for '{mk}': "
                        f"expected {mv!r}, got {meta.get(mk)!r}"
                    )
        return {
            "tick": env_tick,
            "state": raw_state,
            "metadata": meta,
            "path": str(path),
            "state_sha256": got_state_sha,
            "envelope_sha256": exp_env,
        }

    def load_latest_valid(
        self,
        *,
        expected_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Load latest valid verified checkpoint across rolling and archival stores (crash-safe fallback)."""
        candidates: dict[int, list[Path]] = {}
        for folder in (self.rolling_dir, self.archival_dir):
            if not folder.exists():
                continue
            for p in folder.glob("*.ecp.zlib"):
                try:
                    t = self._parse_tick_from_filename(p)
                except Exception:
                    continue
                candidates.setdefault(t, []).append(p)
        for tick in sorted(candidates.keys(), reverse=True):
            for p in candidates[tick]:
                try:
                    return self._load_and_verify_file(p, expected_metadata=expected_metadata)
                except Exception:
                    continue
        return None

    def _verify_file_envelope(self, path: Path) -> int:
        """Fast integrity check verifying filename tick, envelope SHA-256, and inner state tick without array unpacking."""
        file_tick = self._parse_tick_from_filename(path)
        envelope = json.loads(zlib.decompress(path.read_bytes()).decode("utf-8"))
        if not isinstance(envelope, dict) or envelope.get("cp_store_format") != "evoworld_lh_cp_v1":
            raise ValueError(f"Long-horizon checkpoint '{path.name}' invalid cp_store_format")
        exp_env = envelope.get("envelope_sha256")
        clean = {k: v for k, v in envelope.items() if k != "envelope_sha256"}
        got_env = hashlib.sha256(
            json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if not isinstance(exp_env, str) or got_env != exp_env:
            raise ValueError(f"Long-horizon checkpoint '{path.name}' envelope_sha256 mismatch")
        env_tick = int(envelope.get("tick", -1))
        st = envelope.get("state")
        state_tick = int(st.get("tick", -2)) if isinstance(st, dict) else -2
        if env_tick != file_tick or state_tick != env_tick or env_tick < 0:
            raise ValueError(f"Long-horizon checkpoint '{path.name}' tick mismatch")
        return env_tick

    def get_retained_ticks(self, *, verify_files: bool = True) -> tuple[list[int], list[int], list[int]]:
        """Return `(all_ticks, archival_ticks, rolling_ticks)` sorted ascending, excluding unreadable/corrupt files."""
        rolling_t: list[int] = []
        arch_t: list[int] = []
        if self.rolling_dir.exists():
            for p in self.rolling_dir.glob("cp_tick_*.ecp.zlib"):
                try:
                    t = self._verify_file_envelope(p) if verify_files else self._parse_tick_from_filename(p)
                    rolling_t.append(t)
                except Exception:
                    continue
        if self.archival_dir.exists():
            for p in self.archival_dir.glob("arch_tick_*.ecp.zlib"):
                try:
                    t = self._verify_file_envelope(p) if verify_files else self._parse_tick_from_filename(p)
                    arch_t.append(t)
                except Exception:
                    continue
        rolling_t = sorted(set(rolling_t))
        arch_t = sorted(set(arch_t))
        return sorted(set(rolling_t) | set(arch_t)), arch_t, rolling_t

    def get_replay_coverage(self, *, head_tick: int, verify_files: bool = True) -> dict[str, Any]:
        """Accurately report retained checkpoint ticks, reconstructable intervals, and explicit thinning gaps."""
        all_cps, arch_cps, roll_cps = self.get_retained_ticks(verify_files=verify_files)
        if not all_cps:
            return {
                "head_tick": int(head_tick),
                "retained_checkpoints": [],
                "archival_ticks": [],
                "rolling_ticks": [],
                "reconstructable_intervals": [],
                "gaps": [[0, int(head_tick)]] if head_tick >= 0 else [],
                "complete_history": False,
            }
        intervals: list[list[int]] = []
        for idx, cp_t in enumerate(all_cps):
            hi = (
                min(all_cps[idx + 1] - 1, cp_t + self.max_replay_offset, int(head_tick))
                if idx + 1 < len(all_cps)
                else min(int(head_tick), cp_t + self.max_replay_offset)
            )
            if hi >= cp_t:
                if intervals and intervals[-1][1] + 1 >= cp_t:
                    intervals[-1][1] = max(intervals[-1][1], hi)
                else:
                    intervals.append([cp_t, hi])
        gaps: list[list[int]] = []
        if intervals and intervals[0][0] > 0:
            gaps.append([0, intervals[0][0] - 1])
        for idx in range(len(intervals) - 1):
            g_lo = intervals[idx][1] + 1
            g_hi = intervals[idx + 1][0] - 1
            if g_lo <= g_hi:
                gaps.append([g_lo, g_hi])
        if intervals and intervals[-1][1] < int(head_tick):
            gaps.append([intervals[-1][1] + 1, int(head_tick)])
        complete = (
            len(gaps) == 0
            and bool(intervals)
            and intervals[0][0] == 0
            and intervals[-1][1] == int(head_tick)
        )
        return {
            "head_tick": int(head_tick),
            "retained_checkpoints": all_cps,
            "archival_ticks": arch_cps,
            "rolling_ticks": roll_cps,
            "reconstructable_intervals": intervals,
            "gaps": gaps,
            "complete_history": complete,
        }


def enforce_in_memory_bounds(engine: Any, cfg: LongHorizonStorageConfig) -> None:
    """Clamp in-memory history, dead_records, and event_log deques cleanly when bounded storage is enabled."""
    if not cfg.enabled:
        return
    if hasattr(engine, "analytics"):
        engine.analytics.resize_history(cfg.max_in_memory_history)
    if hasattr(engine, "world"):
        w = engine.world
        w.resize_dead_records(cfg.max_in_memory_dead_records)
        if w.event_log.maxlen != cfg.max_in_memory_events:
            from collections import deque

            w.event_log = deque(w.event_log, maxlen=cfg.max_in_memory_events)
