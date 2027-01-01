"""Automated headless research runner, crash recovery, provenance envelopes, exclusive leases, and telemetry (EvoWorld V3.1.2)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
import csv
import ctypes
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import threading
import time
from typing import Any, Callable, Iterator
import uuid
import zlib

from ..persistence.paths import data_root
from ..engine.config import SimulationConfig
from ..engine.kernel import ComputeConfig, enforce_single_thread_blas, get_runtime_blas_info, scoped_blas_threads
from ..engine.simulation import SimulationEngine
from .experiment_runner import _aggregate_stats
from .generation_benchmark import evaluate_archived_generations
from ..persistence.long_horizon import (
    LongHorizonCheckpointStore,
    LongHorizonStorageConfig,
    enforce_in_memory_bounds,
)
from ..persistence.serializer import (
    SAVE_SCHEMA_VERSION,
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)

RESEARCH_CODE_VERSION = "4.0.0"
RESEARCH_CODE_MAJOR_MINOR = "4.0"
CAMPAIGN_COMPATIBILITY_TAG = "evoworld_research_v2"
RESEARCH_CHECKPOINT_FORMAT = "evoworld_research_cp_v1"

# Documented source revisions whose schema and simulation semantics are verified compatible
# for read-only archival viewing/export (never for resume in V4.0-alpha.1).
KNOWN_HISTORICAL_SOURCE_REVISIONS: dict[str, dict[str, str]] = {
    "97ded0397cd3e2e4a9f910a37743f0518f8a2c273345683c8f16353ccaca99ac": {
        "code_version": "3.1.6",
        "revision_label": "V3.1.6-pre-rc1",
    },
    "44ec1e0d33b87f671df5e0197ab275400f8629533131b49630febc919119f9f5": {
        "code_version": "3.1.6",
        "revision_label": "V3.1.6-rc1",
    },
    "9cacd791a19f724979d6cfb299d5ef0d73685f3b34b7759d65eefcab78f83a98": {
        "code_version": "3.1.6-rc2",
        "revision_label": "V3.1.6-rc2",
    },
    "a4c1fc9a27e9059c30218c320b74bceac3989f13e25e9348dda09bba7720b6c4": {
        "code_version": "3.1.6",
        "revision_label": "V3.1.6-stable",
    },
    "f813f65837080e58833a634f86958f3799d29dc26d24392674271dd09ec7b274": {
        "code_version": "4.0.0-alpha.0",
        "revision_label": "V4.0.0-alpha.0",
    },
    "5e3da9325e94827f0d36408ea402b1524cdf45283a9161d5905af9e42bd5418d": {
        "code_version": "4.0.0-alpha.1",
        "revision_label": "V4.0.0-alpha.1",
    },
    "5452e86df345d71bd71097f5c8a253049cdefc32afd407d1a5723f5951326fc6": {
        "code_version": "4.0.0-alpha.2",
        "revision_label": "V4.0.0-alpha.2",
    },
    "4ca1d7eb048cc5f87c6c812d37d9410124226241ffb99fdd0cbccd2f2d11960d": {
        "code_version": "4.0.0-p1a.0",
        "revision_label": "V4.0.0-p1a.0",
    },
    "338bd735e7520bbf1ea8405d427dad4db42a56fadc526002c52550367ad9f769": {
        "code_version": "4.0.0-p1b.0",
        "revision_label": "V4.0.0-p1b.0",
    },
    "e38359c46b232800bc92feac838c20c30ca23ed2c1ce31600974f229ac1e23c3": {
        "code_version": "4.0.0-p1c.0",
        "revision_label": "V4.0.0-p1c.0 / V4.0.0-p1d.1",
    },
    "7732e9cfd78f7f2f206900fa789237c28bef9810e9d1163cbf2c009353c49c0d": {
        "code_version": "4.0.0-p2a.0",
        "revision_label": "V4.0.0-p2a.0",
    },
    "7050d839e32b89c5db11816a5a5fe71447820edcaa5e72425dab74f408585e86": {
        "code_version": "4.0.0-p2b.0",
        "revision_label": "V4.0.0-p2b.0",
    },
    "7adbe01540e51590ec523ce13c83f36b2dd8ea815f4f25e5381a691344f2efc1": {
        "code_version": "4.0.0-rc.1",
        "revision_label": "V4.0.0-rc.1",
    },
    "e003accb00457f6bc37bec8863a037a45eaf5c543224c9d9b18adb022348c6db": {
        "code_version": "4.0.0-rc.2",
        "revision_label": "V4.0.0-rc.2-pre1",
    },
    "6f6408e188f1d30c36cdc7e066e870f5f632dfa4e74f6fe8c79621c6dbfc71da": {
        "code_version": "4.0.0-rc.2",
        "revision_label": "V4.0.0-rc.2",
    },
    "c44701943a6da1019ffbc624bac88360fd288a8d62fe3db465349154900a23a0": {
        "code_version": "4.0.0-rc.3",
        "revision_label": "V4.0.0-rc.3",
    },
}
HISTORICAL_VERIFIABLE_CODE_VERSIONS = ("3.1.5",)
LEGACY_UNVERIFIABLE_CODE_VERSIONS = ("3.1.3", "3.1.4")
HISTORICAL_CAMPAIGN_CODE_VERSIONS = ("3.1.4", "3.1.5", "3.1.6-rc2", "3.1.6")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_CAMPAIGN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

NUMERICAL_PROVENANCE_KEYS = (
    "python_version",
    "numpy_version",
    "pydantic_version",
    "platform",
    "machine",
)


def compute_source_fingerprint() -> str:
    """Compute a deterministic SHA-256 fingerprint across core backend simulation & scenario files."""
    backend_root = Path(__file__).resolve().parents[1]
    hasher = hashlib.sha256()
    for rel_dir in ("engine", "persistence", "analytics", "scenarios"):
        d = backend_root / rel_dir
        if not d.exists():
            continue
        files = sorted(d.rglob("*.py"), key=lambda p: p.relative_to(backend_root).as_posix())
        for pyf in files:
            rel_name = pyf.relative_to(backend_root).as_posix().encode("utf-8")
            hasher.update(rel_name + b"\0" + pyf.read_bytes() + b"\0")
    return hasher.hexdigest()


def get_runtime_provenance_metadata(compatibility_tag: str = CAMPAIGN_COMPATIBILITY_TAG) -> dict[str, Any]:
    """Capture explicit Python, numerical dependency, OS/hardware platform, and source fingerprint metadata."""
    import platform
    import sys
    import numpy as np
    import pydantic
    try:
        import fastapi

        fastapi_ver = fastapi.__version__
    except Exception:
        fastapi_ver = "unavailable"

    return {
        "code_version": RESEARCH_CODE_VERSION,
        "save_schema_version": SAVE_SCHEMA_VERSION,
        "compatibility_tag": compatibility_tag,
        "source_fingerprint": compute_source_fingerprint(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pydantic_version": pydantic.__version__,
        "fastapi_version": fastapi_ver,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "blas_info": get_runtime_blas_info(),
    }


def _normalize_execution_config(
    compute_config: ComputeConfig | dict[str, Any] | None = None,
    storage_config: LongHorizonStorageConfig | dict[str, Any] | None = None,
) -> tuple[ComputeConfig, LongHorizonStorageConfig, dict[str, Any]]:
    """Validate and normalize ComputeConfig + LongHorizonStorageConfig into canonical execution metadata."""
    try:
        comp_cfg = (
            ComputeConfig.reference()
            if compute_config is None
            else ComputeConfig.from_dict(compute_config)
        )
        stor_cfg = (
            LongHorizonStorageConfig()
            if storage_config is None
            else LongHorizonStorageConfig.from_dict(storage_config)
        )
    except Exception as exc:
        raise ValueError(f"Invalid execution configuration: {exc}") from exc
    return (
        comp_cfg,
        stor_cfg,
        {
            "compute_config": comp_cfg.to_dict(),
            "execution_mode": comp_cfg.execution_mode_label(),
            "storage_config": stor_cfg.to_dict(),
        },
    )


def _parse_manifest_execution_config(
    raw_ec: Any,
    *,
    require_complete: bool,
    label: str = "Manifest",
) -> tuple[ComputeConfig, LongHorizonStorageConfig, dict[str, Any] | None]:
    """Validate persisted execution_config dictionary; raise ResearchCheckpointError on tampering."""
    if raw_ec is None:
        if require_complete:
            raise ResearchCheckpointError(
                f"{label} missing required execution_config provenance for {RESEARCH_CODE_VERSION}"
            )
        return ComputeConfig.reference(), LongHorizonStorageConfig(), None
    if not isinstance(raw_ec, dict):
        raise ResearchCheckpointError(f"{label} execution_config must be a JSON object")
    extra = set(raw_ec.keys()) - {"compute_config", "execution_mode", "storage_config"}
    if extra:
        raise ResearchCheckpointError(f"{label} execution_config contains unknown field(s): {sorted(extra)}")
    if "compute_config" not in raw_ec:
        raise ResearchCheckpointError(f"{label} execution_config missing required 'compute_config'")
    try:
        comp_cfg = ComputeConfig.from_dict(raw_ec["compute_config"])
    except Exception as exc:
        raise ResearchCheckpointError(f"{label} invalid execution_config.compute_config: {exc}") from exc
    if "execution_mode" in raw_ec:
        if raw_ec["execution_mode"] != comp_cfg.execution_mode_label():
            raise ResearchCheckpointError(
                f"{label} execution_config.execution_mode '{raw_ec['execution_mode']}' does not match "
                f"compute_config ('{comp_cfg.execution_mode_label()}')"
            )
    elif require_complete:
        raise ResearchCheckpointError(f"{label} execution_config missing 'execution_mode'")
    if "storage_config" in raw_ec:
        try:
            stor_cfg = LongHorizonStorageConfig.from_dict(raw_ec["storage_config"])
        except Exception as exc:
            raise ResearchCheckpointError(f"{label} invalid execution_config.storage_config: {exc}") from exc
    elif require_complete:
        raise ResearchCheckpointError(f"{label} execution_config missing required 'storage_config'")
    else:
        stor_cfg = LongHorizonStorageConfig()

    canonical_ec = {
        "compute_config": comp_cfg.to_dict(),
        "execution_mode": comp_cfg.execution_mode_label(),
        "storage_config": stor_cfg.to_dict(),
    }
    return comp_cfg, stor_cfg, canonical_ec


def verify_runtime_provenance_compatibility(
    expected_prov: Any,
    current_prov: dict[str, Any],
    *,
    allow_mixed_environment: bool = False,
    label: str = "Provenance",
    effective_worker_threads: int | None = None,
) -> list[str]:
    """Verify code revision, source fingerprint, and numerical runtime environment compatibility.

    Returns a list of numerical environment differences if ``allow_mixed_environment=True``;
    raises ``ResearchCheckpointError`` on source mismatch or on any runtime mismatch by default.
    """
    if not isinstance(expected_prov, dict):
        raise ResearchCheckpointError(f"{label} missing creation provenance metadata")

    if expected_prov.get("compatibility_tag") != current_prov.get("compatibility_tag"):
        raise ResearchCheckpointError(
            f"{label} compatibility_tag mismatch: expected '{expected_prov.get('compatibility_tag')}', "
            f"got '{current_prov.get('compatibility_tag')}'"
        )
    if str(expected_prov.get("code_version", "")) != str(current_prov.get("code_version", "")):
        raise ResearchCheckpointError(
            f"{label} code_version mismatch: expected '{expected_prov.get('code_version')}', "
            f"got '{current_prov.get('code_version')}'"
        )
    if str(expected_prov.get("source_fingerprint", "")) != str(current_prov.get("source_fingerprint", "")):
        raise ResearchCheckpointError(f"{label} source_fingerprint mismatch against active runtime")

    mismatches = _compute_numerical_mismatches(
        expected_prov,
        current_prov,
        effective_worker_threads=effective_worker_threads,
    )

    if mismatches and not allow_mixed_environment:
        raise ResearchCheckpointError(
            f"{label} numerical runtime environment mismatch (exact bit-identical reproducibility cannot "
            f"be guaranteed): {'; '.join(mismatches)}. Pass allow_mixed_environment=True only to resume "
            f"explicitly as non-bit-identical mixed-environment execution."
        )
    return mismatches

# Fair CPU worker-slot condition guarding both sequential & multiprocessing jobs
_WORKER_COND = threading.Condition()
_MAX_TOTAL_WORKER_SLOTS = max(2, os.cpu_count() or 2)
_ACTIVE_WORKER_SLOTS = 0

# In-process exclusive ownership lease registry
_LEASES_LOCK = threading.Lock()
_ACTIVE_INPROC_LEASES: dict[str, str] = {}

# Worker-process IPC globals initialized via ProcessPoolExecutor(initializer=...)
_MP_CANCEL: Any = None
_MP_PAUSE: Any = None
_MP_PROGRESS_Q: Any = None


class ResearchCheckpointError(ValueError):
    """Base error for checkpoint verification or provenance rejection."""


class MissingCheckpointError(ResearchCheckpointError):
    """Expected checkpoint file is absent on disk."""


class CheckpointCorruptionError(ResearchCheckpointError):
    """Accidental or structural checkpoint corruption (checksum, decompression, invalid payload)."""


class ForeignCheckpointError(ResearchCheckpointError):
    """Valid checkpoint belonging to another campaign, study, seed, or cell identity."""


class IncompatibleCheckpointError(ResearchCheckpointError):
    """Checkpoint schema, code revision, source fingerprint, or execution config is incompatible."""


class UnverifiableLegacyArtifactError(ResearchCheckpointError):
    """Raised when a pre-checksum historical artifact passes structural parsing but cannot be hash-verified."""


class UnknownSourceRevisionError(ResearchCheckpointError):
    """Raised when a checksum-valid artifact carries an unrecognized source revision or version."""


def assert_all_finite_json(obj: Any, path: str = "root") -> None:
    """Recursively reject NaN and Infinity floating-point values inside persisted artifact data."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ResearchCheckpointError(f"Non-finite floating-point value ({obj}) at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            assert_all_finite_json(v, f"{path}[{idx}]")


def _is_safe_campaign_id(campaign_id: str) -> bool:
    return bool(
        isinstance(campaign_id, str)
        and campaign_id not in ("", ".", "..")
        and _SAFE_CAMPAIGN_ID_RE.fullmatch(campaign_id)
    )


def _extract_normalized_blas_identity(prov: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Extract path-free BLAS backend, version, and active thread count without installation paths."""
    if not isinstance(prov, dict):
        return None, "missing provenance object"
    binfo = prov.get("blas_info")
    if not isinstance(binfo, dict) or not binfo:
        return None, "blas_info unavailable"
    ident = binfo.get("blas_identity") if isinstance(binfo.get("blas_identity"), dict) else {}
    build = binfo.get("build_blas") if isinstance(binfo.get("build_blas"), dict) else {}
    tp_list = binfo.get("threadpool_info") if isinstance(binfo.get("threadpool_info"), list) else []

    raw_backend = (
        binfo.get("blas_library")
        or build.get("name")
        or ident.get("backend")
        or (tp_list[0].get("internal_api") if tp_list and isinstance(tp_list[0], dict) else None)
    )
    backend = str(raw_backend or "").strip().lower()
    if not backend or backend == "unknown":
        return None, "blas backend unavailable"

    raw_ver = (
        build.get("version")
        or ident.get("version")
        or (tp_list[0].get("version") if tp_list and isinstance(tp_list[0], dict) else None)
    )
    version = str(raw_ver or "").strip()

    raw_threads = binfo.get("active_num_threads")
    if raw_threads is None:
        raw_threads = ident.get("active_num_threads")
    if raw_threads is None and tp_list and isinstance(tp_list[0], dict):
        raw_threads = tp_list[0].get("num_threads")
    if raw_threads is None or isinstance(raw_threads, bool):
        return None, "blas active_num_threads unavailable"
    try:
        threads = int(raw_threads)
    except (TypeError, ValueError):
        return None, f"invalid blas active_num_threads ({raw_threads!r})"
    if threads < 1:
        return None, f"invalid blas active_num_threads ({threads})"

    return {"backend": backend, "version": version, "active_num_threads": threads}, None


def _compute_numerical_mismatches(
    expected_prov: Any,
    current_prov: dict[str, Any],
    *,
    effective_worker_threads: int | None = None,
) -> list[str]:
    if not isinstance(expected_prov, dict):
        return []
    mismatches: list[str] = []
    for k in NUMERICAL_PROVENANCE_KEYS:
        ev = expected_prov.get(k)
        cv = current_prov.get(k)
        if str(ev or "") != str(cv or ""):
            mismatches.append(f"{k}: created with '{ev}', current is '{cv}'")

    exp_ver = str(expected_prov.get("code_version") or "").strip()
    require_blas = exp_ver == RESEARCH_CODE_VERSION or (
        isinstance(expected_prov.get("blas_info"), dict) and bool(expected_prov.get("blas_info"))
    )
    if require_blas:
        exp_blas, exp_err = _extract_normalized_blas_identity(expected_prov)
        cur_blas, cur_err = _extract_normalized_blas_identity(current_prov)
        if exp_err is not None:
            mismatches.append(f"expected numerical BLAS metadata unusable: {exp_err}")
        if cur_err is not None:
            mismatches.append(f"current numerical BLAS metadata unusable: {cur_err}")
        if exp_blas is not None and cur_blas is not None:
            if exp_blas["backend"] != cur_blas["backend"]:
                mismatches.append(
                    f"blas backend: created with '{exp_blas['backend']}', current is '{cur_blas['backend']}'"
                )
            if exp_blas["version"] != cur_blas["version"]:
                mismatches.append(
                    f"blas version: created with '{exp_blas['version']}', current is '{cur_blas['version']}'"
                )
            exp_t = (
                int(effective_worker_threads)
                if effective_worker_threads is not None
                else int(exp_blas["active_num_threads"])
            )
            cur_t = (
                int(effective_worker_threads)
                if effective_worker_threads is not None
                else int(cur_blas["active_num_threads"])
            )
            if exp_t != cur_t:
                mismatches.append(
                    f"blas threads: created with {exp_t}, current is {cur_t}"
                )
    return mismatches


def classify_artifact_compatibility(
    *,
    artifact_kind: str,
    code_version: str,
    provenance: Any,
    has_manifest_sha256: bool,
    raw_status: str,
    allow_legacy_without_sha256: bool = False,
    effective_worker_threads: int | None = None,
) -> dict[str, Any]:
    """Separate artifact integrity, source-revision compatibility, numerical runtime compatibility, and resume eligibility.

    Must only be invoked after manifest structure and (if present) manifest_sha256 verification.
    """
    ver = str(code_version or "").strip()
    if not ver or ver == "0.0.0":
        raise ResearchCheckpointError(f"Invalid or corrupted {artifact_kind} code_version '{code_version}'")

    if ver in LEGACY_UNVERIFIABLE_CODE_VERSIONS or (
        allow_legacy_without_sha256 and ver in HISTORICAL_VERIFIABLE_CODE_VERSIONS and not has_manifest_sha256
    ):
        if provenance is not None and not isinstance(provenance, dict):
            raise ResearchCheckpointError(f"Legacy {artifact_kind} provenance must be an object if present")
        return {
            "tier": "legacy_unverifiable",
            "code_version": ver,
            "has_manifest_sha256": has_manifest_sha256,
            "artifact_integrity": "unverifiable_legacy",
            "integrity_status": "unverifiable_legacy",
            "source_compatibility": "legacy_unverifiable",
            "runtime_compatibility": "unverifiable",
            "runtime_mismatches": [],
            "runtime_compatibility_detail": (
                f"Historical {ver} artifact lacks manifest_sha256 integrity checksum and cannot be resumed or verified."
            ),
            "integrity_ok": False,
            "compatible_for_resume": False,
            "compatible_for_mixed_env_resume": False,
            "viewable_readonly": False,
            "revision_label": f"legacy_{ver}",
        }

    if not has_manifest_sha256:
        raise ResearchCheckpointError(f"{artifact_kind} manifest missing required manifest_sha256 checksum")

    known_versions = {
        RESEARCH_CODE_VERSION,
        *{meta["code_version"] for meta in KNOWN_HISTORICAL_SOURCE_REVISIONS.values()},
        *HISTORICAL_VERIFIABLE_CODE_VERSIONS,
    }
    if ver in known_versions:
        if not isinstance(provenance, dict):
            raise ResearchCheckpointError(f"{artifact_kind} ({ver}) manifest missing creation provenance")
        if str(provenance.get("code_version", "")) != ver:
            raise ResearchCheckpointError(
                f"{artifact_kind} provenance code_version '{provenance.get('code_version')}' does not match '{ver}'"
            )
        for pkey in ("numpy_version", "python_version"):
            if not isinstance(provenance.get(pkey), str) or not provenance.get(pkey):
                raise ResearchCheckpointError(f"{artifact_kind} ({ver}) provenance missing '{pkey}'")
        fp = str(provenance.get("source_fingerprint", ""))
        if not _SHA256_HEX_RE.fullmatch(fp) or fp == ("0" * 64):
            raise ResearchCheckpointError(
                f"{artifact_kind} ({ver}) manifest contains invalid provenance source_fingerprint"
            )
    else:
        fp = ""
        if provenance is not None:
            if not isinstance(provenance, dict):
                raise ResearchCheckpointError(f"{artifact_kind} provenance must be an object")
            if "source_fingerprint" in provenance:
                fp = str(provenance.get("source_fingerprint", ""))
                if not _SHA256_HEX_RE.fullmatch(fp) or fp == ("0" * 64):
                    raise ResearchCheckpointError(f"{artifact_kind} manifest contains invalid source_fingerprint")
        return {
            "tier": "unknown_source_revision",
            "code_version": ver,
            "has_manifest_sha256": True,
            "artifact_integrity": "checksum_valid_unsupported_version",
            "integrity_status": "unknown_source_revision",
            "source_compatibility": "unsupported_version",
            "runtime_compatibility": "incompatible_source",
            "runtime_mismatches": [],
            "runtime_compatibility_detail": (
                f"Unsupported version '{ver}'; resuming is blocked."
            ),
            "integrity_ok": False,
            "compatible_for_resume": False,
            "compatible_for_mixed_env_resume": False,
            "viewable_readonly": False,
            "revision_label": f"unsupported_{ver}",
        }

    cur_fp = compute_source_fingerprint()
    if ver == RESEARCH_CODE_VERSION and fp == cur_fp:
        cur_prov = get_runtime_provenance_metadata(CAMPAIGN_COMPATIBILITY_TAG)
        mismatches = _compute_numerical_mismatches(
            provenance,
            cur_prov,
            effective_worker_threads=effective_worker_threads,
        )
        if mismatches:
            runtime_compat = "mixed_environment_requires_opt_in"
            runtime_detail = (
                "Numerical runtime environment mismatch (exact bit-identical reproducibility cannot be guaranteed): "
                + "; ".join(mismatches)
                + ". Explicit opt-in (allow_mixed_environment=True) is required to resume."
            )
            compat_resume = False
        else:
            runtime_compat = "compatible"
            runtime_detail = None
            compat_resume = raw_status != "completed"
        return {
            "tier": "current",
            "code_version": ver,
            "has_manifest_sha256": True,
            "artifact_integrity": "verified",
            "integrity_status": "verified",
            "source_compatibility": "current_source",
            "runtime_compatibility": runtime_compat,
            "runtime_mismatches": mismatches,
            "runtime_compatibility_detail": runtime_detail,
            "integrity_ok": True,
            "compatible_for_resume": compat_resume,
            "compatible_for_mixed_env_resume": raw_status != "completed",
            "viewable_readonly": True,
            "revision_label": RESEARCH_CODE_VERSION,
        }

    hist_info = KNOWN_HISTORICAL_SOURCE_REVISIONS.get(fp)
    if hist_info is not None and hist_info.get("code_version") == ver:
        return {
            "tier": "historical_verifiable",
            "code_version": ver,
            "has_manifest_sha256": True,
            "artifact_integrity": "verified",
            "integrity_status": "verified_historical_readonly",
            "source_compatibility": "historical_compatible_revision",
            "runtime_compatibility": "historical_readonly",
            "runtime_mismatches": [],
            "runtime_compatibility_detail": (
                f"Historical {ver} ({hist_info.get('revision_label', ver)}) revision; "
                f"read-only viewing supported, resume blocked in {RESEARCH_CODE_VERSION}."
            ),
            "integrity_ok": True,
            "compatible_for_resume": False,
            "compatible_for_mixed_env_resume": False,
            "viewable_readonly": raw_status == "completed",
            "revision_label": hist_info.get("revision_label", ver),
        }

    if ver in HISTORICAL_VERIFIABLE_CODE_VERSIONS:
        return {
            "tier": "historical_verifiable",
            "code_version": ver,
            "has_manifest_sha256": True,
            "artifact_integrity": "verified",
            "integrity_status": "verified_historical_readonly",
            "source_compatibility": "historical_compatible_revision",
            "runtime_compatibility": "historical_readonly",
            "runtime_mismatches": [],
            "runtime_compatibility_detail": (
                f"Historical {ver} revision; read-only viewing supported, resume blocked in {RESEARCH_CODE_VERSION}."
            ),
            "integrity_ok": True,
            "compatible_for_resume": False,
            "compatible_for_mixed_env_resume": False,
            "viewable_readonly": raw_status == "completed",
            "revision_label": f"V{ver}",
        }

    return {
        "tier": "unknown_source_revision",
        "code_version": ver,
        "has_manifest_sha256": True,
        "artifact_integrity": "checksum_valid_unknown_source",
        "integrity_status": "unknown_source_revision",
        "source_compatibility": "unknown_source_revision",
        "runtime_compatibility": "incompatible_source",
        "runtime_mismatches": [],
        "runtime_compatibility_detail": (
            f"Unrecognized source revision '{fp[:12]}...' for code_version '{ver}'; resuming is blocked."
        ),
        "integrity_ok": False,
        "compatible_for_resume": False,
        "compatible_for_mixed_env_resume": False,
        "viewable_readonly": False,
        "revision_label": f"unrecognized_{fp[:12]}",
    }


class CampaignLockError(RuntimeError):
    """Raised when another active job or live OS process already owns the target campaign."""


class CampaignAlreadyCompletedError(ValueError):
    """Raised when attempting to resume or overwrite an already completed campaign."""


def _default_campaigns_root() -> Path:
    root = data_root() / "research_campaigns"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write bytes atomically using a unique sibling temporary file + fsync + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(8):
            try:
                os.replace(tmp, target)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.015 * (attempt + 1))
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    _atomic_write_bytes(target, json.dumps(payload, indent=2).encode("utf-8"))


def _is_pid_alive(pid: int) -> bool:
    """Verify cross-platform whether an OS process ID is currently alive."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        if os.name == "nt":
            from ctypes import wintypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            k32.GetExitCodeProcess.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL

            handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = wintypes.DWORD()
                if k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == STILL_ACTIVE
                return False
            finally:
                k32.CloseHandle(handle)
        else:
            os.kill(pid, 0)
            return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


def is_campaign_lease_active(camp_dir: Path, campaign_id: str) -> bool:
    """Check whether `campaign_id` currently holds a live in-process or OS lease."""
    with _LEASES_LOCK:
        if campaign_id in _ACTIVE_INPROC_LEASES:
            return True
    lease_path = camp_dir / "owner.lease.json"
    if not lease_path.exists():
        return False
    try:
        data = json.loads(lease_path.read_text(encoding="utf-8"))
        owner_pid = int(data.get("pid", 0))
        hb = float(data.get("heartbeat_at", 0.0))
        if owner_pid == os.getpid():
            with _LEASES_LOCK:
                return campaign_id in _ACTIVE_INPROC_LEASES
        return _is_pid_alive(owner_pid) and (time.time() - hb) < 30.0
    except Exception:
        return False


def _refresh_campaign_lease(lease_path: Path, campaign_id: str, owner_id: str) -> None:
    if not lease_path.exists():
        return
    try:
        data = json.loads(lease_path.read_text(encoding="utf-8"))
        if data.get("owner_id") == owner_id:
            data["heartbeat_at"] = time.time()
            _atomic_write_json(lease_path, data)
    except Exception:
        pass


@contextmanager
def campaign_lease(camp_dir: Path, campaign_id: str) -> Iterator[tuple[Path, str]]:
    """Acquire an exclusive atomic filesystem + in-process lease for a research campaign."""
    camp_dir.mkdir(parents=True, exist_ok=True)
    lease_path = camp_dir / "owner.lease.json"
    owner_id = f"{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex[:8]}"

    with _LEASES_LOCK:
        if campaign_id in _ACTIVE_INPROC_LEASES:
            raise CampaignLockError(f"Campaign '{campaign_id}' is already active in this process.")
        _ACTIVE_INPROC_LEASES[campaign_id] = owner_id

    acquired = False
    try:
        for _ in range(3):
            payload = {
                "campaign_id": campaign_id,
                "owner_id": owner_id,
                "pid": os.getpid(),
                "acquired_at": time.time(),
                "heartbeat_at": time.time(),
            }
            try:
                fd = os.open(str(lease_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, json.dumps(payload, indent=2).encode("utf-8"))
                finally:
                    os.close(fd)
                acquired = True
                break
            except FileExistsError:
                # Reclaim only if dead PID or stale lease from an earlier killed run
                stale = False
                try:
                    existing = json.loads(lease_path.read_text(encoding="utf-8"))
                    ex_pid = int(existing.get("pid", 0))
                    hb = float(existing.get("heartbeat_at", 0.0))
                    if ex_pid == os.getpid():
                        # Same PID yet not in _ACTIVE_INPROC_LEASES => orphaned by prior crash/test cleanup
                        stale = True
                    elif not _is_pid_alive(ex_pid) or (time.time() - hb) >= 30.0:
                        stale = True
                except Exception:
                    stale = True
                if not stale:
                    raise CampaignLockError(
                        f"Campaign '{campaign_id}' is currently locked by an active process."
                    )
                try:
                    lease_path.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    raise CampaignLockError(
                        f"Could not reclaim stale lease for '{campaign_id}': {exc}"
                    ) from exc

        if not acquired:
            raise CampaignLockError(f"Failed to acquire exclusive lease for campaign '{campaign_id}'")
        yield lease_path, owner_id
    finally:
        with _LEASES_LOCK:
            if _ACTIVE_INPROC_LEASES.get(campaign_id) == owner_id:
                _ACTIVE_INPROC_LEASES.pop(campaign_id, None)
        if acquired and lease_path.exists():
            try:
                existing = json.loads(lease_path.read_text(encoding="utf-8"))
                if existing.get("owner_id") == owner_id:
                    lease_path.unlink()
            except Exception:
                pass


def get_process_memory_info() -> tuple[float | None, float | None, str]:
    """Return (current_rss_mb, os_peak_rss_mb, mode); None when measurement is unavailable."""
    try:
        if os.name == "nt":
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            fn = getattr(k32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                psapi = ctypes.WinDLL("psapi", use_last_error=True)
                fn = psapi.GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            fn.restype = wintypes.BOOL

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            handle = k32.GetCurrentProcess()
            if fn(handle, ctypes.byref(counters), counters.cb):
                cur_mb = round(float(counters.WorkingSetSize) / (1024.0 * 1024.0), 2)
                peak_mb = round(float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0), 2)
                return cur_mb, peak_mb, "windows_working_set"
        else:
            import resource  # type: ignore

            peak_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if os.uname().sysname.lower() == "darwin":
                peak_mb = round(float(peak_raw) / (1024.0 * 1024.0), 2)
            else:
                peak_mb = round(float(peak_raw) / 1024.0, 2)
            cur_mb: float | None = peak_mb
            statm = Path("/proc/self/statm")
            if statm.exists():
                parts = statm.read_text(encoding="utf-8").strip().split()
                if len(parts) >= 2 and parts[1].isdigit():
                    page_kb = os.sysconf("SC_PAGESIZE") / 1024.0
                    cur_mb = round((int(parts[1]) * page_kb) / 1024.0, 2)
            return cur_mb, peak_mb, "posix_rusage"
    except Exception:
        pass
    return None, None, "unavailable"


def get_process_memory_mb() -> float | None:
    """Measure current process physical RSS in MB; returns None if unavailable."""
    return get_process_memory_info()[0]


def _config_fingerprint(
    config_dict: dict[str, Any],
    custom_founders_mode: str | None,
    max_ticks: int,
    target_generation: int | None,
    execution_config: dict[str, Any] | None = None,
) -> str:
    """Canonical SHA-256 fingerprint of shared experiment parameters (normalized across seeds)."""
    norm_cfg = json.loads(json.dumps(config_dict))
    norm_cfg.pop("seed", None)
    payload: dict[str, Any] = {
        "config": norm_cfg,
        "custom_founders_mode": custom_founders_mode,
        "max_ticks": int(max_ticks),
        "target_generation": target_generation,
    }
    if execution_config is not None:
        payload["execution_config"] = execution_config
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def compute_canonical_state_hash(engine: SimulationEngine) -> str:
    """Compute a deterministic SHA-256 hash over ALL simulation-affecting world state.

    Excludes host/wall metadata AND execution kernel selection so bit-identical optimization
    modes (e.g., reference vs csr_only) can be directly verified by canonical world state hash.
    """
    raw = export_simulation_state(engine)
    canonical = {
        "schema_version": raw["schema_version"],
        "config": raw["config"],
        "tick": raw["tick"],
        "next_org_id": raw["next_org_id"],
        "total_births": raw["total_births"],
        "total_deaths": raw["total_deaths"],
        "total_mutations": raw["total_mutations"],
        "max_generation_seen": raw["max_generation_seen"],
        "extinction_recorded": raw["extinction_recorded"],
        "sandbox_modified": raw["sandbox_modified"],
        "custom_founders_mode": raw["custom_founders_mode"],
        "death_cause_totals": raw["death_cause_totals"],
        "rng_streams": raw["rng_streams"],
        "environment": raw["environment"],
        "organisms": raw["organisms"],
        "dead_records": raw["dead_records"],
        "lineages": raw["lineages"],
        "event_log": raw["event_log"],
        "history": raw["history"],
        "lineage_history": raw["lineage_history"],
        "analytics_state": raw["analytics_state"],
        "controller_state": raw["controller_state"],
        "death_heatmap": raw["death_heatmap"],
        "last_energy_ledger": raw["last_energy_ledger"],
        "pending_external_energy_added": raw["pending_external_energy_added"],
        "pending_external_energy_removed": raw["pending_external_energy_removed"],
        "initialization_manifest": raw["initialization_manifest"],
        "generation_archive": raw["generation_archive"],
        "archive_sampling_state": raw["archive_sampling_state"],
        "lost_ages": raw["lost_ages"],
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _init_worker_ipc(cancel_evt: Any, pause_evt: Any, progress_q: Any, single_thread_blas: bool = True) -> None:
    """Initializer executed inside each spawned worker process to bind IPC primitives & limit BLAS threads."""
    if single_thread_blas:
        enforce_single_thread_blas()
    global _MP_CANCEL, _MP_PAUSE, _MP_PROGRESS_Q
    _MP_CANCEL = cancel_evt
    _MP_PAUSE = pause_evt
    _MP_PROGRESS_Q = progress_q


def _acquire_worker_slots(
    requested: int,
    num_tasks: int,
    cancel_check: Callable[[], bool],
    state_cb: Callable[[str], None] | None = None,
) -> tuple[int, bool]:
    """Fairly wait until worker-slot budget permits execution without oversubscription."""
    want = 1 if (int(requested) <= 1 or num_tasks <= 1) else min(int(requested), num_tasks, _MAX_TOTAL_WORKER_SLOTS)
    want = max(1, want)
    global _ACTIVE_WORKER_SLOTS
    with _WORKER_COND:
        while _ACTIVE_WORKER_SLOTS >= _MAX_TOTAL_WORKER_SLOTS:
            if cancel_check():
                return 0, True
            if state_cb is not None:
                state_cb("queued")
            _WORKER_COND.wait(timeout=0.05)
        avail = max(1, _MAX_TOTAL_WORKER_SLOTS - _ACTIVE_WORKER_SLOTS)
        granted = max(1, min(want, avail))
        _ACTIVE_WORKER_SLOTS += granted
        return granted, False


def _release_worker_slots(granted: int) -> None:
    if granted <= 0:
        return
    global _ACTIVE_WORKER_SLOTS
    with _WORKER_COND:
        _ACTIVE_WORKER_SLOTS = max(0, _ACTIVE_WORKER_SLOTS - granted)
        _WORKER_COND.notify_all()


def _checkpoint_file_for_seed(camp_dir: Path, seed: int, seed_idx: int) -> Path:
    return camp_dir / "checkpoints" / f"seed_{seed}_idx_{seed_idx}.json.zlib"


def _write_engine_checkpoint(
    engine: SimulationEngine,
    path: Path,
    *,
    campaign_id: str,
    seed: int,
    seed_idx: int,
    config_fingerprint: str,
    execution_session_index: int = 0,
    runtime_provenance: dict[str, Any] | None = None,
    execution_config: dict[str, Any] | None = None,
) -> str:
    state = export_simulation_state(engine)
    state_canonical = json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    state_sha256 = hashlib.sha256(state_canonical).hexdigest()
    envelope: dict[str, Any] = {
        "cp_format": RESEARCH_CHECKPOINT_FORMAT,
        "code_version": RESEARCH_CODE_VERSION,
        "schema_version": SAVE_SCHEMA_VERSION,
        "compatibility_tag": CAMPAIGN_COMPATIBILITY_TAG,
        "source_fingerprint": compute_source_fingerprint(),
        "campaign_id": campaign_id,
        "seed": int(seed),
        "seed_index": int(seed_idx),
        "config_fingerprint": config_fingerprint,
        "execution_config": execution_config if execution_config is not None else state.get("execution_config"),
        "execution_session_index": int(execution_session_index),
        "runtime_provenance": runtime_provenance or get_runtime_provenance_metadata(CAMPAIGN_COMPATIBILITY_TAG),
        "tick": int(state["tick"]),
        "state_sha256": state_sha256,
        "state": state,
    }
    # SHA-256 checksum for accidental corruption detection; not cryptographic HMAC authentication.
    envelope["envelope_sha256"] = hashlib.sha256(
        json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    blob = zlib.compress(json.dumps(envelope).encode("utf-8"), level=1)
    _atomic_write_bytes(path, blob)
    return str(path)


def _load_and_verify_checkpoint(
    path: Path,
    *,
    expected_campaign_id: str,
    expected_seed: int,
    expected_seed_idx: int,
    expected_config_fingerprint: str,
    expected_max_ticks: int,
    expected_target_generation: int | None = None,
    expected_custom_founders_mode: str | None = None,
    expected_execution_config: dict[str, Any] | None = None,
) -> tuple[SimulationEngine, int]:
    """Load, verify provenance + SHA-256 integrity checksum + inner config parity, and restore a checkpoint.

    Note: ``state_sha256`` and ``config_fingerprint`` are SHA-256 integrity checksums
    comparing the saved checkpoint against the authoritative campaign manifest, not
    cryptographic authentication (HMAC/signatures).
    """
    if not path.exists():
        raise MissingCheckpointError(f"Expected checkpoint file '{path.name}' is missing")
    try:
        raw_bytes = zlib.decompress(path.read_bytes())
        envelope = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise CheckpointCorruptionError(f"Corrupted checkpoint file '{path.name}': {exc}") from exc

    if not isinstance(envelope, dict) or envelope.get("cp_format") != RESEARCH_CHECKPOINT_FORMAT:
        raise CheckpointCorruptionError(
            f"Checkpoint '{path.name}' missing expected '{RESEARCH_CHECKPOINT_FORMAT}' provenance envelope"
        )
    exp_env_sha = envelope.get("envelope_sha256")
    if isinstance(exp_env_sha, str) and exp_env_sha:
        env_no_sha = {k: v for k, v in envelope.items() if k != "envelope_sha256"}
        comp_env_sha = hashlib.sha256(
            json.dumps(env_no_sha, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if comp_env_sha != exp_env_sha:
            raise CheckpointCorruptionError(
                f"Checkpoint '{path.name}' envelope SHA-256 checksum verification failed"
            )
    else:
        raise CheckpointCorruptionError(
            f"Checkpoint '{path.name}' missing required envelope_sha256 checksum"
        )

    if str(envelope.get("campaign_id")) != expected_campaign_id:
        raise ForeignCheckpointError(
            f"Checkpoint '{path.name}' belongs to campaign '{envelope.get('campaign_id')}', expected '{expected_campaign_id}'"
        )
    if int(envelope.get("seed", -1)) != int(expected_seed) or int(envelope.get("seed_index", -1)) != int(expected_seed_idx):
        raise ForeignCheckpointError(
            f"Checkpoint '{path.name}' seed provenance ({envelope.get('seed')}, idx={envelope.get('seed_index')}) "
            f"does not match expected ({expected_seed}, idx={expected_seed_idx})"
        )

    if envelope.get("compatibility_tag") != CAMPAIGN_COMPATIBILITY_TAG:
        raise IncompatibleCheckpointError(
            f"Checkpoint '{path.name}' incompatible compatibility_tag '{envelope.get('compatibility_tag')}'"
        )
    if envelope.get("schema_version") != SAVE_SCHEMA_VERSION:
        raise IncompatibleCheckpointError(
            f"Checkpoint '{path.name}' schema_version '{envelope.get('schema_version')}' != '{SAVE_SCHEMA_VERSION}'"
        )
    if str(envelope.get("code_version", "")) != RESEARCH_CODE_VERSION:
        raise IncompatibleCheckpointError(
            f"Checkpoint '{path.name}' incompatible code_version '{envelope.get('code_version')}' (expected '{RESEARCH_CODE_VERSION}')"
        )
    cur_fp = compute_source_fingerprint()
    if str(envelope.get("source_fingerprint", "")) != cur_fp:
        raise IncompatibleCheckpointError(
            f"Checkpoint '{path.name}' source_fingerprint mismatch against active runtime"
        )
    if str(envelope.get("config_fingerprint", "")) != expected_config_fingerprint:
        raise IncompatibleCheckpointError(
            f"Checkpoint '{path.name}' configuration fingerprint mismatch"
        )

    state = envelope.get("state")
    if not isinstance(state, dict):
        raise CheckpointCorruptionError(f"Checkpoint '{path.name}' missing simulation state object")

    computed_sha = hashlib.sha256(
        json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if computed_sha != str(envelope.get("state_sha256", "")):
        raise CheckpointCorruptionError(
            f"Checkpoint '{path.name}' state SHA-256 checksum verification failed"
        )

    cp_tick = int(envelope.get("tick", -1))
    state_tick = int(state.get("tick", -2))
    if cp_tick != state_tick or cp_tick < 0 or cp_tick > expected_max_ticks:
        raise CheckpointCorruptionError(
            f"Checkpoint '{path.name}' tick {cp_tick}/{state_tick} invalid for max_ticks={expected_max_ticks}"
        )

    state_cfg = state.get("config") or {}
    if not isinstance(state_cfg, dict):
        raise CheckpointCorruptionError(f"Checkpoint '{path.name}' inner state config is not an object")
    if int(state_cfg.get("seed", -1)) != int(expected_seed):
        raise ForeignCheckpointError(
            f"Checkpoint '{path.name}' inner state seed {state_cfg.get('seed')} != expected {expected_seed}"
        )

    inner_custom_mode = state.get("custom_founders_mode")
    if inner_custom_mode != expected_custom_founders_mode:
        raise IncompatibleCheckpointError(
            f"Checkpoint '{path.name}' inner custom_founders_mode '{inner_custom_mode}' != expected '{expected_custom_founders_mode}'"
        )

    # Validate persisted execution configuration if expected
    if expected_execution_config is not None:
        _, _, cp_ec = _parse_manifest_execution_config(
            envelope.get("execution_config"),
            require_complete=True,
            label=f"Checkpoint '{path.name}'",
        )
        if cp_ec != expected_execution_config:
            raise IncompatibleCheckpointError(
                f"Checkpoint '{path.name}' execution_config mismatch against authoritative manifest"
            )

    # Recompute expected config fingerprint directly from restored inner simulation config (A5)
    # so re-hashed inner config tampering (e.g., altered mutation_rate or world limits) is rejected.
    recomputed_inner_fp = _config_fingerprint(
        state_cfg,
        custom_founders_mode=inner_custom_mode,
        max_ticks=expected_max_ticks,
        target_generation=expected_target_generation,
        execution_config=expected_execution_config,
    )
    if recomputed_inner_fp != expected_config_fingerprint:
        raise IncompatibleCheckpointError(
            f"Checkpoint '{path.name}' inner state configuration fingerprint mismatch against manifest"
        )

    exp_compute = (
        ComputeConfig.from_dict(expected_execution_config["compute_config"])
        if expected_execution_config is not None
        else None
    )
    try:
        engine = import_simulation_state(state, compute_config=exp_compute)
    except SaveValidationError as exc:
        raise CheckpointCorruptionError(f"Checkpoint '{path.name}' failed save validation: {exc}") from exc

    return engine, cp_tick


def _build_seed_run_record(
    engine: SimulationEngine,
    seed: int,
    seed_idx: int,
    prior_ticks: int,
    session_ticks: int,
    stop_reason: str,
    partial: bool,
    session_wall_s: float,
    cumulative_wall_s: float,
    session_cpu_s: float,
    cumulative_cpu_s: float,
    rss_cur: float | None,
    rss_peak: float | None,
    mem_mode: str,
    saved_cp_path: str | None,
    bench_summary: dict[str, Any] | None,
    canonical_hash: str,
    parent_blas_info: dict[str, Any] | None = None,
    worker_blas_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    exact_final = engine.analytics.build_snapshot(record=False)
    hist = list(engine.analytics.history)
    if not hist or hist[-1]["tick"] != exact_final["tick"]:
        hist.append(exact_final)
    total_ticks = prior_ticks + session_ticks
    return {
        "seed": seed,
        "seed_index": seed_idx,
        "status": "interrupted" if partial else "completed",
        "partial": partial,
        "prior_ticks_completed": prior_ticks,
        "session_ticks_executed": session_ticks,
        "ticks_executed": total_ticks,
        "final_tick": engine.world.tick,
        "stop_reason": stop_reason,
        "canonical_state_hash": canonical_hash,
        "session_wall_seconds": round(session_wall_s, 4),
        "wall_seconds": round(cumulative_wall_s, 4),
        "session_cpu_seconds": round(session_cpu_s, 4),
        "cpu_seconds": round(cumulative_cpu_s, 4),
        "session_ticks_per_second": round(session_ticks / max(1e-6, session_wall_s), 1),
        "ticks_per_second": round(total_ticks / max(1e-6, cumulative_wall_s), 1),
        "worker_pid": os.getpid(),
        "worker_rss_mb": rss_cur,
        "worker_peak_rss_mb": rss_peak,
        "memory_measurement_mode": mem_mode,
        "final_population": exact_final["population"],
        "herbivores": exact_final["herbivores"],
        "omnivores": exact_final["omnivores"],
        "carnivores": exact_final["carnivores"],
        "total_births": exact_final["total_births"],
        "total_deaths": exact_final["total_deaths"],
        "current_max_generation": exact_final["current_max_generation"],
        "historical_max_generation": exact_final["historical_max_generation"],
        "genetic_diversity": exact_final["genetic_diversity"],
        "neural_diversity": exact_final["neural_diversity"],
        "avg_completed_lifespan": exact_final["avg_completed_lifespan"],
        "avg_speed": exact_final["avg_speed"],
        "avg_body_size": exact_final["avg_body_size"],
        "avg_vision": exact_final["avg_vision"],
        "extinct": exact_final["population"] == 0,
        "checkpoint_count": len(engine.replay.checkpoints),
        "saved_checkpoint_file": saved_cp_path,
        "archived_generations": sorted({r["generation"] for r in engine.world.generation_archive}),
        "generation_benchmarks": bench_summary,
        "initialization_manifest": dict(engine.world.initialization_manifest),
        "history_sample": hist[:: max(1, len(hist) // 50)],
        "parent_blas_info": parent_blas_info,
        "worker_blas_info": worker_blas_info,
    }


def _run_seed_core(
    task: dict[str, Any],
    cancel_check: Callable[[], bool],
    pause_check: Callable[[], bool],
    emit_progress: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    """Execute or resume one seed deterministically under scoped worker BLAS thread governance."""
    cc_dict = task.get("compute_config")
    compute_cfg = ComputeConfig.from_dict(cc_dict) if isinstance(cc_dict, dict) else ComputeConfig.reference()
    parent_blas_info = get_runtime_blas_info()
    in_main = multiprocessing.current_process().name == "MainProcess"
    if not in_main and bool(compute_cfg.single_thread_blas_in_workers):
        enforce_single_thread_blas()
    guard = scoped_blas_threads(bool(compute_cfg.single_thread_blas_in_workers)) if in_main else nullcontext()
    with guard:
        worker_blas_info = get_runtime_blas_info()
        return _run_seed_core_impl(
            task,
            cancel_check,
            pause_check,
            emit_progress,
            parent_blas_info=parent_blas_info,
            worker_blas_info=worker_blas_info,
        )


def _run_seed_core_impl(
    task: dict[str, Any],
    cancel_check: Callable[[], bool],
    pause_check: Callable[[], bool],
    emit_progress: Callable[[dict[str, Any]], None],
    *,
    parent_blas_info: dict[str, Any] | None = None,
    worker_blas_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inner implementation of _run_seed_core."""
    cfg = SimulationConfig.model_validate(task["config"])
    campaign_id = str(task["campaign_id"])
    seed = int(task["seed"])
    seed_idx = int(task["seed_index"])
    cfg.seed = seed
    max_ticks = int(task["max_ticks"])
    target_generation = task.get("target_generation")
    custom_mode = task.get("custom_founders_mode")
    checkpoint_interval = int(task.get("checkpoint_interval", 0))
    camp_dir = Path(task["campaign_dir"])
    cfg_fp = str(task["config_fingerprint"])
    resume_cp_file = task.get("resume_checkpoint_file")
    prior_wall_s = float(task.get("prior_wall_seconds", 0.0))
    prior_cpu_s = float(task.get("prior_cpu_seconds", 0.0))
    run_benchmarks = bool(task.get("evaluate_benchmarks", False))

    t0 = time.perf_counter()
    c0 = time.process_time()

    cc_dict = task.get("compute_config")
    compute_cfg = ComputeConfig.from_dict(cc_dict) if isinstance(cc_dict, dict) else ComputeConfig.reference()
    sc_dict = task.get("storage_config")
    storage_cfg = LongHorizonStorageConfig.from_dict(sc_dict) if isinstance(sc_dict, dict) else LongHorizonStorageConfig()
    exec_cfg = task.get("execution_config") or {
        "compute_config": compute_cfg.to_dict(),
        "execution_mode": compute_cfg.execution_mode_label(),
        "storage_config": storage_cfg.to_dict(),
    }
    lh_expected_meta = {
        "campaign_id": campaign_id,
        "seed": int(seed),
        "seed_index": int(seed_idx),
        "config_fingerprint": cfg_fp,
        "execution_config": exec_cfg,
        "code_version": RESEARCH_CODE_VERSION,
        "schema_version": SAVE_SCHEMA_VERSION,
        "source_fingerprint": compute_source_fingerprint(),
    }

    lh_store: LongHorizonCheckpointStore | None = None
    if storage_cfg.enabled:
        lh_store = LongHorizonCheckpointStore(camp_dir / f"lh_seed_{seed}_idx_{seed_idx}", storage_cfg)

    if resume_cp_file:
        if task.get("resume_checkpoint_source") == "long_horizon_backup" and lh_store is not None:
            try:
                b_info = lh_store._load_and_verify_file(
                    Path(resume_cp_file), expected_metadata=lh_expected_meta
                )
                engine = import_simulation_state(b_info["state"], compute_config=compute_cfg)
                prior_ticks = int(b_info["tick"])
            except Exception as exc:
                raise ResearchCheckpointError(
                    f"Verified long-horizon backup '{resume_cp_file}' failed restore: {exc}"
                ) from exc
        else:
            engine, prior_ticks = _load_and_verify_checkpoint(
                Path(resume_cp_file),
                expected_campaign_id=campaign_id,
                expected_seed=seed,
                expected_seed_idx=seed_idx,
                expected_config_fingerprint=cfg_fp,
                expected_max_ticks=max_ticks,
                expected_target_generation=target_generation,
                expected_custom_founders_mode=custom_mode,
                expected_execution_config=exec_cfg,
            )
            engine.set_compute_config(compute_cfg)
        engine.auto_checkpoints = checkpoint_interval > 0
        if lh_store is not None:
            enforce_in_memory_bounds(engine, storage_cfg)
            lh_store.metric_log.reconcile_after_resume(prior_ticks)
    else:
        engine = SimulationEngine(
            cfg,
            custom_founders_mode=custom_mode,
            auto_checkpoints=(checkpoint_interval > 0),
            checkpoint_interval=max(10, checkpoint_interval) if checkpoint_interval > 0 else 100,
            compute_config=compute_cfg,
        )
        prior_ticks = 0
        if lh_store is not None:
            enforce_in_memory_bounds(engine, storage_cfg)
            lh_store.save_checkpoint(export_simulation_state(engine), metadata=lh_expected_meta, head_tick=0)

    cp_path = _checkpoint_file_for_seed(camp_dir, seed, seed_idx)
    saved_cp_path: str | None = resume_cp_file
    stop_reason = "tick_limit"
    interrupted = False
    session_ticks = 0

    rss_cur, rss_peak, mem_mode = get_process_memory_info()
    emit_progress(
        {
            "seed": seed,
            "seed_index": seed_idx,
            "pid": os.getpid(),
            "state": "running",
            "tick": engine.world.tick,
            "max_ticks": max_ticks,
            "rss_mb": rss_cur,
            "peak_rss_mb": rss_peak,
            "cpu_seconds": round(prior_cpu_s + (time.process_time() - c0), 4),
            "checkpoint_file": saved_cp_path,
            "checkpoint_saved": False,
        }
    )

    def _save_cp_now() -> str:
        if lh_store is not None:
            lh_store.save_checkpoint(
                export_simulation_state(engine),
                metadata=lh_expected_meta,
                head_tick=engine.world.tick,
            )
        return _write_engine_checkpoint(
            engine,
            cp_path,
            campaign_id=campaign_id,
            seed=seed,
            seed_idx=seed_idx,
            config_fingerprint=cfg_fp,
            execution_session_index=int(task.get("execution_session_index", 0)),
            runtime_provenance=task.get("runtime_provenance"),
            execution_config=exec_cfg,
        )

    def _wait_if_paused() -> bool:
        announced_pause = False
        while pause_check():
            if cancel_check():
                return True
            if not announced_pause:
                announced_pause = True
                nonlocal saved_cp_path
                saved_cp_path = _save_cp_now()
                rc, rp, _ = get_process_memory_info()
                emit_progress(
                    {
                        "seed": seed,
                        "seed_index": seed_idx,
                        "pid": os.getpid(),
                        "state": "paused",
                        "tick": engine.world.tick,
                        "max_ticks": max_ticks,
                        "rss_mb": rc,
                        "peak_rss_mb": rp,
                        "cpu_seconds": round(prior_cpu_s + (time.process_time() - c0), 4),
                        "checkpoint_file": saved_cp_path,
                        "checkpoint_saved": True,
                    }
                )
            time.sleep(0.04)
        if announced_pause:
            rc, rp, _ = get_process_memory_info()
            emit_progress(
                {
                    "seed": seed,
                    "seed_index": seed_idx,
                    "pid": os.getpid(),
                    "state": "running",
                    "tick": engine.world.tick,
                    "max_ticks": max_ticks,
                    "rss_mb": rc,
                    "peak_rss_mb": rp,
                    "cpu_seconds": round(prior_cpu_s + (time.process_time() - c0), 4),
                    "checkpoint_file": saved_cp_path,
                    "checkpoint_saved": False,
                }
            )
        return cancel_check()

    poll_stride = 10
    while engine.world.tick < max_ticks:
        if not engine.world.organisms:
            stop_reason = "extinction"
            break
        if target_generation is not None and engine.world.max_generation_seen >= int(target_generation):
            stop_reason = "generation_limit"
            break

        if _wait_if_paused():
            interrupted = True
            stop_reason = "cancelled"
            saved_cp_path = _save_cp_now()
            break

        engine.step_once()
        session_ticks += 1

        if lh_store is not None and storage_cfg.metric_log_interval_ticks > 0 and (
            engine.world.tick % storage_cfg.metric_log_interval_ticks == 0
        ):
            snap = engine.analytics.build_snapshot(record=False)
            lh_store.metric_log.append_metric(
                {
                    "tick": int(engine.world.tick),
                    "population": len(engine.world.organisms),
                    "total_births": int(engine.world.total_births),
                    "total_deaths": int(engine.world.total_deaths),
                    "max_generation_seen": int(engine.world.max_generation_seen),
                    "genetic_diversity": float(snap.get("genetic_diversity", 0.0)),
                    "neural_diversity": float(snap.get("neural_diversity", 0.0)),
                    "energy_residual": float(engine.world.last_energy_ledger.get("energy_residual", 0.0)),
                }
            )

        cp_written = False
        if checkpoint_interval > 0 and (engine.world.tick % checkpoint_interval == 0):
            saved_cp_path = _save_cp_now()
            cp_written = True

        if not engine.world.organisms:
            stop_reason = "extinction"
            break
        if target_generation is not None and engine.world.max_generation_seen >= int(target_generation):
            stop_reason = "generation_limit"
            break

        if cp_written or (engine.world.tick % poll_stride == 0) or (engine.world.tick == max_ticks):
            rc, rp, _ = get_process_memory_info()
            emit_progress(
                {
                    "seed": seed,
                    "seed_index": seed_idx,
                    "pid": os.getpid(),
                    "state": "running",
                    "tick": engine.world.tick,
                    "max_ticks": max_ticks,
                    "rss_mb": rc,
                    "peak_rss_mb": rp,
                    "cpu_seconds": round(prior_cpu_s + (time.process_time() - c0), 4),
                    "checkpoint_file": saved_cp_path,
                    "checkpoint_saved": cp_written,
                }
            )

    bench_summary = None
    if not interrupted and run_benchmarks and engine.world.generation_archive:
        bench_summary = evaluate_archived_generations(
            engine.world.generation_archive,
            brain_mode=cfg.behavior.brain_mode,
            neural_cfg=cfg.neural,
            eval_seed=9001,
            max_per_generation=2,
            max_ticks_per_trial=120,
            control_cb=_wait_if_paused,
        )
        if bench_summary.get("cancelled") or cancel_check():
            interrupted = True
            stop_reason = "cancelled"
            saved_cp_path = _save_cp_now()

    if checkpoint_interval > 0 or interrupted:
        saved_cp_path = _save_cp_now()

    sess_wall_s = time.perf_counter() - t0
    sess_cpu_s = time.process_time() - c0
    cum_wall_s = prior_wall_s + sess_wall_s
    cum_cpu_s = prior_cpu_s + sess_cpu_s
    rss_cur, rss_peak, mem_mode = get_process_memory_info()
    canon_hash = compute_canonical_state_hash(engine)

    rec = _build_seed_run_record(
        engine=engine,
        seed=seed,
        seed_idx=seed_idx,
        prior_ticks=prior_ticks,
        session_ticks=session_ticks,
        stop_reason=stop_reason,
        partial=interrupted,
        session_wall_s=sess_wall_s,
        cumulative_wall_s=cum_wall_s,
        session_cpu_s=sess_cpu_s,
        cumulative_cpu_s=cum_cpu_s,
        rss_cur=rss_cur,
        rss_peak=rss_peak,
        mem_mode=mem_mode,
        saved_cp_path=saved_cp_path,
        bench_summary=bench_summary,
        canonical_hash=canon_hash,
        parent_blas_info=parent_blas_info,
        worker_blas_info=worker_blas_info,
    )
    rec["execution_session_index"] = int(task.get("execution_session_index", 0))
    emit_progress(
        {
            "seed": seed,
            "seed_index": seed_idx,
            "pid": os.getpid(),
            "state": "interrupted" if interrupted else "completed",
            "tick": engine.world.tick,
            "max_ticks": max_ticks,
            "rss_mb": rss_cur,
            "peak_rss_mb": rss_peak,
            "cpu_seconds": round(cum_cpu_s, 4),
            "checkpoint_file": saved_cp_path,
            "checkpoint_saved": bool(saved_cp_path),
        }
    )
    return rec


def _execute_single_research_seed(task: dict[str, Any]) -> dict[str, Any]:
    """Picklable top-level worker executing one seeded campaign inside ProcessPoolExecutor."""
    def _cancel_chk() -> bool:
        return bool(_MP_CANCEL is not None and _MP_CANCEL.is_set())

    def _pause_chk() -> bool:
        return bool(_MP_PAUSE is not None and _MP_PAUSE.is_set())

    def _emit(msg: dict[str, Any]) -> None:
        if _MP_PROGRESS_Q is not None:
            try:
                _MP_PROGRESS_Q.put_nowait(msg)
            except Exception:
                pass

    return _run_seed_core(task, _cancel_chk, _pause_chk, _emit)


def _save_manifest(
    manifest_path: Path,
    payload: dict[str, Any],
    db: Any = None,
) -> None:
    clean = {k: v for k, v in payload.items() if k != "manifest_sha256"}
    # Unkeyed SHA-256 checksum for accidental corruption detection (not cryptographic HMAC authentication).
    clean["manifest_sha256"] = hashlib.sha256(
        json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    _atomic_write_json(manifest_path, clean)
    if db is not None:
        db.upsert_research_campaign(
            campaign_id=clean["campaign_id"],
            label=clean["label"],
            status=clean["status"],
            completed_seeds=len(clean["completed_runs"]),
            total_seeds=len(clean["seeds"]),
            max_ticks=int(clean["max_ticks"]),
            manifest_path=str(manifest_path),
            error=clean.get("error"),
        )


def _build_research_summary(
    *,
    campaign_id: str,
    manifest_path: Path,
    label: str,
    status: str,
    cancelled: bool,
    config: SimulationConfig,
    custom_founders_mode: str | None,
    seeds: list[int],
    max_ticks: int,
    target_generation: int | None,
    completed_runs: list[dict[str, Any]],
    partial_runs: list[dict[str, Any]],
    prior_ticks_completed: int,
    session_ticks_executed: int,
    session_wall_s: float,
    prior_campaign_wall_s: float,
    session_parent_cpu_s: float,
    prior_parent_cpu_s: float,
    prior_worker_cpu_s: float,
    rss_start: float | None,
    rss_end: float | None,
    parent_peak_rss: float | None,
    peak_concurrent_tree_rss: float | None,
    mem_mode: str,
    eff_workers: int,
    backend_used: str,
    creation_provenance: dict[str, Any] | None = None,
    sessions: list[dict[str, Any]] | None = None,
    mixed_env_used: bool = False,
    error: str | None = None,
    execution_config: dict[str, Any] | None = None,
    recovery_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    total_ticks_accumulated = prior_ticks_completed + session_ticks_executed
    cumulative_wall_s = prior_campaign_wall_s + session_wall_s

    all_runs_for_cpu = [*completed_runs, *partial_runs]
    if eff_workers > 1:
        session_worker_cpu = sum(float(r.get("session_cpu_seconds", 0.0)) for r in all_runs_for_cpu)
        cumulative_worker_cpu = sum(float(r.get("cpu_seconds", 0.0)) for r in all_runs_for_cpu)
    else:
        session_worker_cpu = session_parent_cpu_s
        cumulative_worker_cpu = prior_worker_cpu_s + session_parent_cpu_s

    cumulative_parent_cpu = prior_parent_cpu_s + session_parent_cpu_s

    def _agg(k: str) -> dict[str, float | None]:
        return _aggregate_stats([float(r[k]) for r in completed_runs])

    if completed_runs:
        aggregated: dict[str, Any] = {
            "num_runs": len(completed_runs),
            "incomplete_runs": len(partial_runs),
            "seeds": [r["seed"] for r in completed_runs],
            "max_ticks": max_ticks,
            "target_generation": target_generation,
            "extinction_runs": sum(1 for r in completed_runs if r["extinct"]),
            "generation_limit_reached": sum(1 for r in completed_runs if r["stop_reason"] == "generation_limit"),
            "final_population": _agg("final_population"),
            "historical_max_generation": _agg("historical_max_generation"),
            "total_births": _agg("total_births"),
            "genetic_diversity": _agg("genetic_diversity"),
            "neural_diversity": _agg("neural_diversity"),
            "avg_speed": _agg("avg_speed"),
            "avg_body_size": _agg("avg_body_size"),
            "avg_vision": _agg("avg_vision"),
        }
    else:
        aggregated = {
            "num_runs": 0,
            "incomplete_runs": len(partial_runs),
            "seeds": [],
            "max_ticks": max_ticks,
            "target_generation": target_generation,
        }

    compat_peak = peak_concurrent_tree_rss if peak_concurrent_tree_rss is not None else parent_peak_rss
    session_tps = round(session_ticks_executed / max(1e-6, session_wall_s), 1)
    cum_tps = round(total_ticks_accumulated / max(1e-6, cumulative_wall_s), 1)

    return {
        "campaign_id": campaign_id,
        "manifest_path": str(manifest_path),
        "label": label,
        "status": status,
        "cancelled": cancelled,
        "error": error,
        "config": config.model_dump(),
        "custom_founders_mode": custom_founders_mode,
        "resources": {
            "prior_ticks_completed": prior_ticks_completed,
            "session_ticks_executed": session_ticks_executed,
            "total_ticks_accumulated": total_ticks_accumulated,
            "total_simulated_ticks": total_ticks_accumulated,
            "session_wall_seconds": round(session_wall_s, 4),
            "cumulative_wall_seconds": round(cumulative_wall_s, 4),
            "wall_seconds": round(cumulative_wall_s, 4),
            "session_parent_cpu_seconds": round(session_parent_cpu_s, 4),
            "parent_cpu_seconds": round(cumulative_parent_cpu, 4),
            "session_worker_cpu_seconds": round(session_worker_cpu, 4),
            "worker_cpu_seconds": round(cumulative_worker_cpu, 4),
            "sum_worker_cpu_seconds": round(cumulative_worker_cpu, 4),
            "session_ticks_per_second": session_tps,
            "cumulative_ticks_per_second": cum_tps,
            "aggregate_ticks_per_second": cum_tps,
            "rss_start_mb": rss_start,
            "rss_end_mb": rss_end,
            "parent_rss_mb": rss_end,
            "parent_peak_rss_mb": parent_peak_rss,
            "peak_process_tree_rss_mb": peak_concurrent_tree_rss,
            "peak_rss_mb": compat_peak,
            "memory_measurement_available": compat_peak is not None,
            "memory_measurement_mode": mem_mode,
            "memory_measurement_scope": "concurrent_process_tree_samples",
            "parallel_workers": eff_workers,
            "backend": backend_used,
        },
        "aggregated": aggregated,
        "provenance": dict(creation_provenance) if creation_provenance is not None else get_runtime_provenance_metadata(),
        "sessions": list(sessions or []),
        "mixed_environment_used": bool(mixed_env_used),
        "reproducibility_guarantee": (
            "mixed_environment_not_bit_identical" if mixed_env_used else "same_environment_deterministic"
        ),
        "execution_config": dict(execution_config or {}),
        "recovery_events": list(recovery_events or []),
        "runs": completed_runs,
        "partial_runs": partial_runs,
    }


def _clean_orphan_temps(camp_dir: Path) -> None:
    for pattern in (".*.tmp", "checkpoints/.*.tmp"):
        for p in camp_dir.glob(pattern):
            try:
                p.unlink()
            except OSError:
                pass


def _execute_campaign_internal(
    *,
    campaign_id: str,
    camp_dir: Path,
    manifest_path: Path,
    config: SimulationConfig,
    seed_list: list[int],
    max_ticks: int,
    target_generation: int | None,
    custom_founders_mode: str | None,
    label: str,
    parallel_workers: int,
    checkpoint_interval: int,
    evaluate_benchmarks: bool,
    config_fingerprint: str,
    existing_completed: dict[int, dict[str, Any]],
    existing_partial: dict[int, dict[str, Any]],
    prior_campaign_wall_s: float,
    prior_parent_cpu_s: float,
    prior_worker_cpu_s: float,
    cancel_event: threading.Event | None,
    pause_event: threading.Event | None,
    progress_cb: Callable[..., None] | None,
    state_cb: Callable[[str], None] | None,
    db: Any,
    lease_ctx: tuple[Path, str] | None = None,
    creation_provenance: dict[str, Any] | None = None,
    sessions: list[dict[str, Any]] | None = None,
    session_index: int = 0,
    session_provenance: dict[str, Any] | None = None,
    mixed_env_used: bool = False,
    compute_config: ComputeConfig | None = None,
    storage_config: LongHorizonStorageConfig | None = None,
    existing_recovery_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    norm_compute, norm_storage, exec_cfg = _normalize_execution_config(compute_config, storage_config)
    recovery_events: list[dict[str, Any]] = list(existing_recovery_events or [])
    lease_mgr = nullcontext(lease_ctx) if lease_ctx is not None else campaign_lease(camp_dir, campaign_id)
    with lease_mgr as (lease_path, owner_id):
        _clean_orphan_temps(camp_dir)
        t_start = time.perf_counter()
        c_start = time.process_time()
        rss_start, _, mem_mode = get_process_memory_info()
        cur_sess_prov = dict(session_provenance) if session_provenance is not None else get_runtime_provenance_metadata(CAMPAIGN_COMPATIBILITY_TAG)
        frozen_creation_prov = dict(creation_provenance) if creation_provenance is not None else dict(cur_sess_prov)
        sessions_list = list(sessions) if sessions is not None else [
            {
                "session_index": int(session_index),
                "started_at": round(time.time(), 3),
                "mixed_environment": False,
                "environment_mismatches": [],
                **cur_sess_prov,
            }
        ]

        pending_tasks: list[dict[str, Any]] = []
        seed_states: dict[str, dict[str, Any]] = {}
        prior_ticks_total = 0

        for idx, s in enumerate(seed_list):
            if s in existing_completed:
                rec = existing_completed[s]
                prior_ticks_total += int(rec["final_tick"])
                seed_states[str(s)] = {
                    "seed": s,
                    "seed_index": idx,
                    "tick": rec["final_tick"],
                    "max_ticks": max_ticks,
                    "state": "completed",
                    "checkpoint_file": rec.get("saved_checkpoint_file"),
                    "cpu_seconds": rec.get("cpu_seconds", 0.0),
                }
                continue

            # Reconcile crash recovery across partial_runs, manifest seed_states, and disk checkpoints
            prev_part = existing_partial.get(s)
            candidate_paths: list[Path] = []
            if prev_part and prev_part.get("saved_checkpoint_file"):
                candidate_paths.append(Path(str(prev_part["saved_checkpoint_file"])))
            det_cp_path = _checkpoint_file_for_seed(camp_dir, s, idx)
            if det_cp_path.exists() and det_cp_path not in candidate_paths:
                candidate_paths.append(det_cp_path)

            resume_cp: str | None = None
            resume_source = "primary"
            verified_tick = 0
            prior_wall = float(prev_part.get("wall_seconds", 0.0)) if prev_part else 0.0
            prior_cpu = float(prev_part.get("cpu_seconds", 0.0)) if prev_part else 0.0

            primary_err: Exception | None = None
            missing_expected_cp: Path | None = None
            for cand in candidate_paths:
                if cand.exists():
                    try:
                        _, cp_tick = _load_and_verify_checkpoint(
                            cand,
                            expected_campaign_id=campaign_id,
                            expected_seed=s,
                            expected_seed_idx=idx,
                            expected_config_fingerprint=config_fingerprint,
                            expected_max_ticks=max_ticks,
                            expected_target_generation=target_generation,
                            expected_custom_founders_mode=custom_founders_mode,
                            expected_execution_config=exec_cfg,
                        )
                        resume_cp = str(cand)
                        verified_tick = cp_tick
                        break
                    except (ForeignCheckpointError, IncompatibleCheckpointError):
                        raise
                    except (CheckpointCorruptionError, MissingCheckpointError) as exc:
                        primary_err = exc
                        continue
                elif prev_part and prev_part.get("saved_checkpoint_file") == str(cand):
                    missing_expected_cp = cand

            if resume_cp is None and norm_storage.enabled:
                lh_dir = camp_dir / f"lh_seed_{s}_idx_{idx}"
                if lh_dir.exists():
                    lh_store = LongHorizonCheckpointStore(lh_dir, norm_storage)
                    lh_expected_meta = {
                        "campaign_id": campaign_id,
                        "seed": int(s),
                        "seed_index": int(idx),
                        "config_fingerprint": config_fingerprint,
                        "execution_config": exec_cfg,
                        "code_version": RESEARCH_CODE_VERSION,
                        "schema_version": SAVE_SCHEMA_VERSION,
                        "source_fingerprint": compute_source_fingerprint(),
                    }
                    backup = lh_store.load_latest_valid(expected_metadata=lh_expected_meta)
                    if backup is not None and int(backup["tick"]) <= max_ticks:
                        try:
                            import_simulation_state(backup["state"], compute_config=norm_compute)
                        except SaveValidationError as exc:
                            backup = None
                            if primary_err is None:
                                primary_err = ResearchCheckpointError(
                                    f"Long-horizon backup failed simulation state validation: {exc}"
                                )
                    elif backup is not None:
                        backup = None

                    if backup is not None:
                        rec_tick = int(backup["tick"])
                        prev_recorded = int(prev_part.get("final_tick", 0)) if prev_part else 0
                        lost_interval = [rec_tick + 1, prev_recorded] if prev_recorded > rec_tick else None
                        lh_store.metric_log.reconcile_after_resume(rec_tick)
                        resume_cp = str(backup["path"])
                        resume_source = "long_horizon_backup"
                        verified_tick = rec_tick
                        recovery_events.append(
                            {
                                "seed": int(s),
                                "seed_index": int(idx),
                                "source": "long_horizon_backup",
                                "recovered_tick": rec_tick,
                                "previous_recorded_tick": prev_recorded,
                                "lost_tick_interval": lost_interval,
                                "backup_file": str(backup["path"]),
                                "reason": (
                                    str(primary_err)
                                    if primary_err is not None
                                    else (
                                        f"Missing primary checkpoint '{missing_expected_cp}'"
                                        if missing_expected_cp is not None
                                        else "Primary checkpoint absent; restored from long-horizon store"
                                    )
                                ),
                                "recorded_at": time.time(),
                            }
                        )

            if resume_cp is None:
                if primary_err is not None:
                    raise primary_err
                if missing_expected_cp is not None:
                    raise MissingCheckpointError(
                        f"Missing expected partial checkpoint file '{missing_expected_cp}' for seed {s}"
                    )

            prior_ticks_total += verified_tick
            seed_states[str(s)] = {
                "seed": s,
                "seed_index": idx,
                "tick": verified_tick,
                "max_ticks": max_ticks,
                "state": "queued",
                "checkpoint_file": resume_cp,
                "cpu_seconds": prior_cpu,
            }
            pending_tasks.append(
                {
                    "campaign_id": campaign_id,
                    "config": config.model_dump(),
                    "seed": s,
                    "seed_index": idx,
                    "max_ticks": max_ticks,
                    "target_generation": target_generation,
                    "custom_founders_mode": custom_founders_mode,
                    "checkpoint_interval": checkpoint_interval,
                    "campaign_dir": str(camp_dir),
                    "config_fingerprint": config_fingerprint,
                    "resume_checkpoint_file": resume_cp,
                    "resume_checkpoint_source": resume_source,
                    "prior_wall_seconds": prior_wall,
                    "prior_cpu_seconds": prior_cpu,
                    "evaluate_benchmarks": evaluate_benchmarks,
                    "execution_session_index": int(session_index),
                    "runtime_provenance": cur_sess_prov,
                    "compute_config": norm_compute.to_dict(),
                    "storage_config": norm_storage.to_dict(),
                    "execution_config": exec_cfg,
                }
            )

        total_ticks_budget = max(1, len(seed_list) * max_ticks)

        def _emit_parent_progress() -> None:
            if progress_cb is None:
                return
            done_ticks = sum(int(st.get("tick", 0)) for st in seed_states.values())
            completed_seeds = sum(1 for st in seed_states.values() if st.get("state") == "completed")
            details = {
                "campaign_id": campaign_id,
                "completed_seeds": completed_seeds,
                "total_seeds": len(seed_list),
                "completed_ticks": done_ticks,
                "total_ticks": total_ticks_budget,
                "prior_ticks_completed": prior_ticks_total,
                "session_ticks_executed": max(0, done_ticks - prior_ticks_total),
                "seed_states": dict(seed_states),
            }
            try:
                progress_cb(done_ticks, total_ticks_budget, details)
            except TypeError:
                progress_cb(done_ticks, total_ticks_budget)

        def _persist_manifest(
            cur_status: str,
            err: str | None = None,
            cum_wall_override: float | None = None,
            cum_pcpu_override: float | None = None,
            cum_wcpu_override: float | None = None,
        ) -> dict[str, Any]:
            comp_sorted = [existing_completed[s] for s in seed_list if s in existing_completed]
            part_sorted = [existing_partial[s] for s in seed_list if s in existing_partial and s not in existing_completed]
            manifest = {
                "campaign_id": campaign_id,
                "label": label,
                "code_version": RESEARCH_CODE_VERSION,
                "schema_version": SAVE_SCHEMA_VERSION,
                "compatibility_tag": CAMPAIGN_COMPATIBILITY_TAG,
                "provenance": frozen_creation_prov,
                "sessions": sessions_list,
                "mixed_environment_used": bool(mixed_env_used),
                "reproducibility_guarantee": (
                    "mixed_environment_not_bit_identical" if mixed_env_used else "same_environment_deterministic"
                ),
                "config_fingerprint": config_fingerprint,
                "execution_config": exec_cfg,
                "recovery_events": recovery_events,
                "status": cur_status,
                "error": err,
                "config": config.model_dump(),
                "custom_founders_mode": custom_founders_mode,
                "seeds": seed_list,
                "max_ticks": max_ticks,
                "target_generation": target_generation,
                "checkpoint_interval": checkpoint_interval,
                "evaluate_benchmarks": evaluate_benchmarks,
                "parallel_workers": parallel_workers,
                "seed_states": seed_states,
                "completed_runs": comp_sorted,
                "partial_runs": part_sorted,
                "cumulative_wall_seconds": round(
                    cum_wall_override if cum_wall_override is not None else prior_campaign_wall_s, 4
                ),
                "cumulative_parent_cpu_seconds": round(
                    cum_pcpu_override if cum_pcpu_override is not None else prior_parent_cpu_s, 4
                ),
                "cumulative_worker_cpu_seconds": round(
                    cum_wcpu_override if cum_wcpu_override is not None else prior_worker_cpu_s, 4
                ),
                "updated_at": time.time(),
            }
            _save_manifest(manifest_path, manifest, db=db)
            _refresh_campaign_lease(lease_path, campaign_id, owner_id)
            return manifest

        def _cancel_chk() -> bool:
            return bool(cancel_event is not None and cancel_event.is_set())

        _persist_manifest("queued")
        _emit_parent_progress()

        eff_workers, cancelled_while_queued = _acquire_worker_slots(
            parallel_workers,
            len(pending_tasks),
            _cancel_chk,
            state_cb=state_cb,
        )

        cancelled = cancelled_while_queued
        failed_err: str | None = None
        use_mp = eff_workers > 1 and len(pending_tasks) > 1
        backend_used = f"process_pool({eff_workers})" if use_mp else "sequential(1)"

        observed_worker_rss_by_pid: dict[int, float | None] = {}
        concurrent_tree_samples: list[float] = []
        if rss_start is not None:
            concurrent_tree_samples.append(rss_start)

        completed_session_runs: list[dict[str, Any]] = []
        last_manifest_flush = time.perf_counter()

        try:
            if not cancelled:
                if state_cb is not None and (pause_event is None or not pause_event.is_set()):
                    state_cb("running")
                _persist_manifest("running")

                if use_mp:
                    st_blas = bool(compute_config is None or compute_config.single_thread_blas_in_workers)
                    ctx = multiprocessing.get_context("spawn")
                    mp_cancel = ctx.Event()
                    mp_pause = ctx.Event()
                    mp_progress_q = ctx.Queue()

                    with scoped_blas_threads(st_blas), ProcessPoolExecutor(
                        max_workers=eff_workers,
                        mp_context=ctx,
                        initializer=_init_worker_ipc,
                        initargs=(mp_cancel, mp_pause, mp_progress_q, st_blas),
                    ) as pool:
                        futs = {pool.submit(_execute_single_research_seed, t): t["seed"] for t in pending_tasks}
                        pending_futs = set(futs.keys())

                        while pending_futs:
                            if cancel_event is not None and cancel_event.is_set() and not mp_cancel.is_set():
                                mp_cancel.set()
                                mp_pause.clear()
                                cancelled = True

                            if pause_event is not None:
                                if pause_event.is_set() and not mp_pause.is_set():
                                    mp_pause.set()
                                elif not pause_event.is_set() and mp_pause.is_set():
                                    mp_pause.clear()
                                    if state_cb is not None:
                                        state_cb("running")

                            should_flush_manifest = False
                            while True:
                                try:
                                    msg = mp_progress_q.get_nowait()
                                except Exception:
                                    break
                                s_key = str(msg["seed"])
                                seed_states[s_key] = {
                                    "seed": msg["seed"],
                                    "seed_index": msg.get("seed_index", 0),
                                    "tick": msg["tick"],
                                    "max_ticks": msg["max_ticks"],
                                    "state": msg["state"],
                                    "checkpoint_file": msg.get("checkpoint_file"),
                                    "cpu_seconds": msg.get("cpu_seconds", 0.0),
                                }
                                if msg.get("checkpoint_saved"):
                                    should_flush_manifest = True
                                pid = msg.get("pid")
                                if pid is not None and msg.get("rss_mb") is not None:
                                    if msg["state"] in ("completed", "interrupted"):
                                        observed_worker_rss_by_pid.pop(pid, None)
                                    else:
                                        observed_worker_rss_by_pid[pid] = msg["rss_mb"]
                                cur_p_rss = get_process_memory_mb()
                                if cur_p_rss is not None:
                                    active_sum = sum(v for v in observed_worker_rss_by_pid.values() if v is not None)
                                    concurrent_tree_samples.append(round(cur_p_rss + active_sum, 2))
                                _emit_parent_progress()

                            if mp_pause.is_set() and not mp_cancel.is_set():
                                running_seeds = [st for st in seed_states.values() if st.get("state") == "running"]
                                paused_seeds = [st for st in seed_states.values() if st.get("state") == "paused"]
                                if not running_seeds and paused_seeds:
                                    if state_cb is not None:
                                        state_cb("paused")
                                    should_flush_manifest = True

                            done_now = [f for f in list(pending_futs) if f.done()]
                            for fut in done_now:
                                pending_futs.remove(fut)
                                res = fut.result()
                                s_val = int(res["seed"])
                                completed_session_runs.append(res)
                                if res.get("partial"):
                                    existing_partial[s_val] = res
                                    seed_states[str(s_val)]["state"] = "interrupted"
                                    cancelled = True
                                else:
                                    existing_completed[s_val] = res
                                    existing_partial.pop(s_val, None)
                                    seed_states[str(s_val)]["state"] = "completed"
                                _emit_parent_progress()
                                should_flush_manifest = True

                            if should_flush_manifest or (time.perf_counter() - last_manifest_flush >= 0.5):
                                st_lbl = "paused" if mp_pause.is_set() else ("cancelling" if mp_cancel.is_set() else "running")
                                _persist_manifest(st_lbl)
                                last_manifest_flush = time.perf_counter()

                            if pending_futs:
                                time.sleep(0.03)

                        if cancelled:
                            for pf in pending_futs:
                                pf.cancel()
                else:
                    def _seq_pause() -> bool:
                        return bool(pause_event is not None and pause_event.is_set())

                    def _seq_emit(msg: dict[str, Any]) -> None:
                        s_key = str(msg["seed"])
                        seed_states[s_key] = {
                            "seed": msg["seed"],
                            "seed_index": msg.get("seed_index", 0),
                            "tick": msg["tick"],
                            "max_ticks": msg["max_ticks"],
                            "state": msg["state"],
                            "checkpoint_file": msg.get("checkpoint_file"),
                            "cpu_seconds": msg.get("cpu_seconds", 0.0),
                        }
                        if msg.get("state") == "paused" and state_cb is not None:
                            state_cb("paused")
                            _persist_manifest("paused")
                        elif msg.get("state") == "running" and state_cb is not None and not _seq_pause():
                            state_cb("running")
                        elif msg.get("checkpoint_saved"):
                            _persist_manifest("running")
                        if msg.get("rss_mb") is not None:
                            concurrent_tree_samples.append(float(msg["rss_mb"]))
                        _emit_parent_progress()

                    for task in pending_tasks:
                        if _cancel_chk():
                            cancelled = True
                            break
                        res = _run_seed_core(task, _cancel_chk, _seq_pause, _seq_emit)
                        s_val = int(res["seed"])
                        completed_session_runs.append(res)
                        if res.get("partial"):
                            existing_partial[s_val] = res
                            cancelled = True
                            _emit_parent_progress()
                            _persist_manifest("cancelling")
                            break
                        existing_completed[s_val] = res
                        existing_partial.pop(s_val, None)
                        _emit_parent_progress()
                        _persist_manifest("running")

        except Exception as exc:
            failed_err = str(exc)
            _persist_manifest("failed", err=failed_err)
            raise
        finally:
            _release_worker_slots(eff_workers)

        session_wall_s = time.perf_counter() - t_start
        session_parent_cpu_s = time.process_time() - c_start
        rss_end, parent_peak_rss, mem_mode_end = get_process_memory_info()
        if mem_mode == "unavailable":
            mem_mode = mem_mode_end
        if rss_end is not None:
            concurrent_tree_samples.append(rss_end)

        peak_concurrent_tree_rss = (
            round(max(concurrent_tree_samples), 2) if concurrent_tree_samples else None
        )
        session_ticks_executed = sum(int(r.get("session_ticks_executed", 0)) for r in completed_session_runs)
        session_wcpu = (
            sum(float(r.get("session_cpu_seconds", 0.0)) for r in completed_session_runs)
            if use_mp
            else session_parent_cpu_s
        )

        comp_sorted = [existing_completed[s] for s in seed_list if s in existing_completed]
        part_sorted = [existing_partial[s] for s in seed_list if s in existing_partial and s not in existing_completed]

        if _cancel_chk():
            cancelled = True
        final_status = "cancelled" if cancelled else "completed"
        _persist_manifest(
            final_status,
            cum_wall_override=prior_campaign_wall_s + session_wall_s,
            cum_pcpu_override=prior_parent_cpu_s + session_parent_cpu_s,
            cum_wcpu_override=prior_worker_cpu_s + session_wcpu,
        )

        return _build_research_summary(
            campaign_id=campaign_id,
            manifest_path=manifest_path,
            label=label,
            status=final_status,
            cancelled=cancelled,
            config=config,
            custom_founders_mode=custom_founders_mode,
            seeds=seed_list,
            max_ticks=max_ticks,
            target_generation=target_generation,
            completed_runs=comp_sorted,
            partial_runs=part_sorted,
            prior_ticks_completed=prior_ticks_total,
            session_ticks_executed=session_ticks_executed,
            session_wall_s=session_wall_s,
            prior_campaign_wall_s=prior_campaign_wall_s,
            session_parent_cpu_s=session_parent_cpu_s,
            prior_parent_cpu_s=prior_parent_cpu_s,
            prior_worker_cpu_s=prior_worker_cpu_s,
            rss_start=rss_start,
            rss_end=rss_end,
            parent_peak_rss=parent_peak_rss,
            peak_concurrent_tree_rss=peak_concurrent_tree_rss,
            mem_mode=mem_mode,
            eff_workers=eff_workers,
            backend_used=backend_used,
            creation_provenance=frozen_creation_prov,
            sessions=sessions_list,
            mixed_env_used=mixed_env_used,
            error=failed_err,
            execution_config=exec_cfg,
            recovery_events=recovery_events,
        )


def run_research_campaign(
    config: SimulationConfig,
    seeds: list[int],
    max_ticks: int = 2000,
    target_generation: int | None = None,
    custom_founders_mode: str | None = None,
    label: str = "Automated Research Campaign",
    parallel_workers: int = 1,
    checkpoint_interval: int = 0,
    checkpoint_dir: str | None = None,
    campaigns_root: str | Path | None = None,
    evaluate_benchmarks: bool = False,
    cancel_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    progress_cb: Callable[..., None] | None = None,
    state_cb: Callable[[str], None] | None = None,
    db: Any = None,
    compute_config: ComputeConfig | None = None,
    storage_config: LongHorizonStorageConfig | None = None,
) -> dict[str, Any]:
    """Execute automated headless multi-seed research with cooperative MP, provenance, and leases."""
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds list cannot be empty")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("Duplicate seeds are not permitted in a research campaign (prevents seed/checkpoint ambiguity)")

    root = Path(campaigns_root) if campaigns_root is not None else (
        Path(checkpoint_dir) if checkpoint_dir is not None else _default_campaigns_root()
    )
    campaign_id = f"camp_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    camp_dir = root / campaign_id
    camp_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = camp_dir / "manifest.json"
    norm_comp, norm_stor, exec_cfg = _normalize_execution_config(compute_config, storage_config)
    cfg_fp = _config_fingerprint(
        config.model_dump(),
        custom_founders_mode,
        int(max_ticks),
        target_generation,
        execution_config=exec_cfg,
    )
    init_prov = get_runtime_provenance_metadata(CAMPAIGN_COMPATIBILITY_TAG)
    init_sessions = [
        {
            "session_index": 0,
            "started_at": round(time.time(), 3),
            "mixed_environment": False,
            "environment_mismatches": [],
            **init_prov,
        }
    ]

    return _execute_campaign_internal(
        campaign_id=campaign_id,
        camp_dir=camp_dir,
        manifest_path=manifest_path,
        config=config,
        seed_list=seed_list,
        max_ticks=int(max_ticks),
        target_generation=target_generation,
        custom_founders_mode=custom_founders_mode,
        label=label,
        parallel_workers=int(parallel_workers),
        checkpoint_interval=int(checkpoint_interval),
        evaluate_benchmarks=bool(evaluate_benchmarks),
        config_fingerprint=cfg_fp,
        existing_completed={},
        existing_partial={},
        prior_campaign_wall_s=0.0,
        prior_parent_cpu_s=0.0,
        prior_worker_cpu_s=0.0,
        cancel_event=cancel_event,
        pause_event=pause_event,
        progress_cb=progress_cb,
        state_cb=state_cb,
        db=db,
        creation_provenance=init_prov,
        sessions=init_sessions,
        session_index=0,
        session_provenance=init_prov,
        mixed_env_used=False,
        compute_config=norm_comp,
        storage_config=norm_stor,
    )


def _validate_campaign_manifest_common(
    m: Any,
    cid_hint: str,
) -> tuple[str, SimulationConfig, list[int], str, dict[int, dict[str, Any]], dict[int, dict[str, Any]], dict[str, Any]]:
    """Shared strict validation and compatibility classification for research campaign manifests."""
    assert_all_finite_json(m, f"campaign[{cid_hint}]")
    if not isinstance(m, dict):
        raise ResearchCheckpointError("Campaign manifest must be a JSON object")
    cid = str(m.get("campaign_id") or cid_hint)
    if m.get("compatibility_tag") != CAMPAIGN_COMPATIBILITY_TAG:
        raise ResearchCheckpointError(
            f"Incompatible campaign compatibility_tag '{m.get('compatibility_tag')}'"
        )

    exp_msha = m.get("manifest_sha256")
    if isinstance(exp_msha, str) and exp_msha:
        clean_m = {k: v for k, v in m.items() if k != "manifest_sha256"}
        comp_msha = hashlib.sha256(
            json.dumps(clean_m, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if comp_msha != exp_msha:
            raise ResearchCheckpointError("Manifest SHA-256 checksum verification failed")
        has_sha = True
    else:
        has_sha = False

    code_ver = str(m.get("code_version", ""))
    _, _, parsed_ec = _parse_manifest_execution_config(
        m.get("execution_config"),
        require_complete=(code_ver == RESEARCH_CODE_VERSION),
        label=f"Campaign '{cid}'",
    )
    config = SimulationConfig.model_validate(m["config"])
    seed_list = [int(s) for s in m["seeds"]]
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ResearchCheckpointError("Campaign manifest contains empty or duplicate seeds")
    expected_fp = _config_fingerprint(
        m["config"],
        m.get("custom_founders_mode"),
        int(m["max_ticks"]),
        m.get("target_generation"),
        execution_config=(parsed_ec if code_ver == RESEARCH_CODE_VERSION or m.get("execution_config") is not None else None),
    )
    if m.get("config_fingerprint") and str(m.get("config_fingerprint")) != expected_fp:
        raise ResearchCheckpointError("Campaign manifest config_fingerprint mismatch")

    sessions = m.get("sessions")
    if sessions is not None:
        if not isinstance(sessions, list) or any(not isinstance(s, dict) for s in sessions):
            raise ResearchCheckpointError("Campaign manifest sessions must be an array of objects")

    comp_runs = m.get("completed_runs", [])
    part_runs = m.get("partial_runs", [])
    if not isinstance(comp_runs, list) or not isinstance(part_runs, list):
        raise ResearchCheckpointError("Campaign manifest run lists must be arrays")
    seed_set = set(seed_list)
    existing_completed: dict[int, dict[str, Any]] = {}
    for r in comp_runs:
        if not isinstance(r, dict) or int(r.get("seed", -1)) not in seed_set:
            raise ResearchCheckpointError("Campaign manifest completed_runs contains invalid or foreign seed")
        s_val = int(r["seed"])
        if s_val in existing_completed:
            raise ResearchCheckpointError(f"Campaign manifest contains duplicate completed seed {s_val}")
        if isinstance(sessions, list) and "execution_session_index" in r:
            idx = int(r["execution_session_index"])
            if idx < 0 or idx >= len(sessions):
                raise ResearchCheckpointError(f"Campaign completed run invalid execution_session_index {idx}")
        existing_completed[s_val] = r

    existing_partial: dict[int, dict[str, Any]] = {}
    for r in part_runs:
        if not isinstance(r, dict) or int(r.get("seed", -1)) not in seed_set:
            raise ResearchCheckpointError("Campaign manifest partial_runs contains invalid or foreign seed")
        s_val = int(r["seed"])
        if s_val in existing_partial:
            raise ResearchCheckpointError(f"Campaign manifest contains duplicate partial seed {s_val}")
        if s_val in existing_completed:
            raise ResearchCheckpointError(f"Campaign manifest seed {s_val} overlaps completed and partial runs")
        if isinstance(sessions, list) and "execution_session_index" in r:
            idx = int(r["execution_session_index"])
            if idx < 0 or idx >= len(sessions):
                raise ResearchCheckpointError(f"Campaign partial run invalid execution_session_index {idx}")
        existing_partial[s_val] = r

    raw_status = str(m.get("status", "unknown"))
    if raw_status == "completed" and len(existing_completed) != len(seed_list):
        raise ResearchCheckpointError(
            f"Campaign manifest status is 'completed' but completed_runs ({len(existing_completed)}) != total seeds ({len(seed_list)})"
        )

    code_ver = str(m.get("code_version", ""))
    eff_wt = (
        1
        if isinstance(parsed_ec, dict) and bool((parsed_ec.get("compute_config") or {}).get("single_thread_blas_in_workers"))
        else None
    )
    compat = classify_artifact_compatibility(
        artifact_kind="campaign",
        code_version=code_ver,
        provenance=m.get("provenance"),
        has_manifest_sha256=has_sha,
        raw_status=raw_status,
        allow_legacy_without_sha256=True,
        effective_worker_threads=eff_wt,
    )
    return cid, config, seed_list, expected_fp, existing_completed, existing_partial, compat


def resume_research_campaign(
    campaign_id: str,
    campaigns_root: str | Path | None = None,
    db: Any = None,
    parallel_workers: int | None = None,
    allow_mixed_environment: bool = False,
    cancel_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    progress_cb: Callable[..., None] | None = None,
    state_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Safely resume an interrupted/crashed campaign under exclusive ownership lock and provenance verification."""
    root = Path(campaigns_root) if campaigns_root is not None else _default_campaigns_root()
    camp_dir = root / campaign_id
    manifest_path = camp_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Campaign manifest not found for '{campaign_id}'")

    with campaign_lease(camp_dir, campaign_id) as lease_ctx:
        if not manifest_path.exists():
            raise FileNotFoundError(f"Campaign manifest not found for '{campaign_id}'")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ResearchCheckpointError(f"Corrupted campaign manifest '{campaign_id}': {exc}") from exc

        cid, config, seed_list, expected_fp, existing_completed, existing_partial, compat = (
            _validate_campaign_manifest_common(manifest, campaign_id)
        )
        if cid != campaign_id:
            raise ResearchCheckpointError("Campaign manifest ID mismatch")
        if compat["tier"] != "current":
            if compat["tier"] == "unknown_source_revision":
                raise UnknownSourceRevisionError(
                    f"Campaign '{campaign_id}' carries unrecognized code_version/source_fingerprint "
                    f"('{compat['code_version']}') and cannot be resumed under '{RESEARCH_CODE_VERSION}'."
                )
            raise ResearchCheckpointError(
                f"Historical or legacy campaign code_version '{compat['code_version']}' cannot be resumed under "
                f"'{RESEARCH_CODE_VERSION}'; read-only inspection is supported for verified historical archives."
            )

        rec_comp, rec_stor, _rec_ec = _parse_manifest_execution_config(
            manifest.get("execution_config"),
            require_complete=True,
            label=f"Campaign '{campaign_id}'",
        )
        prov = manifest.get("provenance")
        cur_prov = get_runtime_provenance_metadata(CAMPAIGN_COMPATIBILITY_TAG)
        mismatches = verify_runtime_provenance_compatibility(
            prov,
            cur_prov,
            allow_mixed_environment=allow_mixed_environment,
            label=f"Campaign '{campaign_id}'",
            effective_worker_threads=(1 if rec_comp.single_thread_blas_in_workers else None),
        )
        if manifest.get("status") == "completed":
            raise CampaignAlreadyCompletedError(
                f"Campaign '{campaign_id}' is already completed and cannot be overwritten."
            )

        prior_sessions = list(manifest.get("sessions", []))
        sess_idx = len(prior_sessions)
        next_session = {
            "session_index": sess_idx,
            "started_at": round(time.time(), 3),
            "mixed_environment": bool(mismatches),
            "environment_mismatches": list(mismatches),
            **cur_prov,
        }
        updated_sessions = [*prior_sessions, next_session]
        mixed_used = (
            bool(manifest.get("mixed_environment_used", False))
            or any(bool(s.get("mixed_environment")) for s in prior_sessions if isinstance(s, dict))
            or bool(mismatches)
        )
        eff_par = int(parallel_workers) if parallel_workers is not None else int(manifest.get("parallel_workers", 1))
        return _execute_campaign_internal(
            campaign_id=campaign_id,
            camp_dir=camp_dir,
            manifest_path=manifest_path,
            config=config,
            seed_list=seed_list,
            max_ticks=int(manifest["max_ticks"]),
            target_generation=manifest.get("target_generation"),
            custom_founders_mode=manifest.get("custom_founders_mode"),
            label=str(manifest["label"]),
            parallel_workers=eff_par,
            checkpoint_interval=int(manifest.get("checkpoint_interval", 500)),
            evaluate_benchmarks=bool(manifest.get("evaluate_benchmarks", False)),
            config_fingerprint=expected_fp,
            existing_completed=existing_completed,
            existing_partial=existing_partial,
            prior_campaign_wall_s=float(manifest.get("cumulative_wall_seconds", 0.0)),
            prior_parent_cpu_s=float(manifest.get("cumulative_parent_cpu_seconds", 0.0)),
            prior_worker_cpu_s=float(manifest.get("cumulative_worker_cpu_seconds", 0.0)),
            cancel_event=cancel_event,
            pause_event=pause_event,
            progress_cb=progress_cb,
            state_cb=state_cb,
            db=db,
            lease_ctx=lease_ctx,
            creation_provenance=dict(prov),
            sessions=updated_sessions,
            session_index=sess_idx,
            session_provenance=cur_prov,
            mixed_env_used=mixed_used,
            compute_config=rec_comp,
            storage_config=rec_stor,
            existing_recovery_events=list(manifest.get("recovery_events", [])),
        )


def _inspect_campaign_manifest_path(mpath: Path, cid_hint: str) -> dict[str, Any]:
    cid = cid_hint
    m: dict[str, Any] = {}
    try:
        m = json.loads(mpath.read_text(encoding="utf-8"))
        cid, _config, seed_list, _expected_fp, existing_completed, _existing_partial, compat = (
            _validate_campaign_manifest_common(m, cid_hint)
        )
        raw_status = str(m.get("status", "unknown"))
        code_ver = compat["code_version"]
        comp_runs = m.get("completed_runs", [])

        tier = compat["tier"]
        if tier == "current":
            err_msg = m.get("error")
            if raw_status != "completed" and compat["runtime_compatibility"] == "mixed_environment_requires_opt_in" and not err_msg:
                err_msg = compat["runtime_compatibility_detail"]
            return {
                "campaign_id": cid,
                "updated_at": m.get("updated_at", mpath.stat().st_mtime),
                "label": m.get("label", cid),
                "status": raw_status,
                "artifact_integrity": compat["artifact_integrity"],
                "integrity_status": "verified",
                "source_compatibility": compat["source_compatibility"],
                "runtime_compatibility": compat["runtime_compatibility"],
                "runtime_mismatches": compat["runtime_mismatches"],
                "runtime_compatibility_detail": compat["runtime_compatibility_detail"],
                "integrity_ok": True,
                "compatible_for_resume": compat["compatible_for_resume"],
                "compatible_for_mixed_env_resume": compat["compatible_for_mixed_env_resume"],
                "completed_seeds": len(comp_runs),
                "total_seeds": len(seed_list),
                "max_ticks": m.get("max_ticks", 0),
                "manifest_path": str(mpath),
                "error": err_msg,
            }

        if tier == "legacy_unverifiable":
            return {
                "campaign_id": cid,
                "updated_at": m.get("updated_at", mpath.stat().st_mtime),
                "label": m.get("label", cid),
                "status": "legacy_unverifiable",
                "artifact_integrity": compat["artifact_integrity"],
                "integrity_status": "unverifiable_legacy",
                "source_compatibility": compat["source_compatibility"],
                "runtime_compatibility": compat["runtime_compatibility"],
                "runtime_mismatches": [],
                "runtime_compatibility_detail": compat["runtime_compatibility_detail"],
                "integrity_ok": False,
                "compatible_for_resume": False,
                "compatible_for_mixed_env_resume": False,
                "historical_code_version": code_ver,
                "completed_seeds": len(comp_runs),
                "total_seeds": len(seed_list),
                "max_ticks": m.get("max_ticks", 0),
                "manifest_path": str(mpath),
                "error": (
                    f"Historical {code_ver} campaign manifest lacks manifest_sha256 checksum and cannot be verified or resumed."
                ),
            }

        if tier == "unknown_source_revision":
            fp_short = str((m.get("provenance") or {}).get("source_fingerprint", ""))[:12]
            return {
                "campaign_id": cid,
                "updated_at": m.get("updated_at", mpath.stat().st_mtime),
                "label": m.get("label", cid),
                "status": "unknown_source_revision",
                "artifact_integrity": compat["artifact_integrity"],
                "integrity_status": "unknown_source_revision",
                "source_compatibility": compat["source_compatibility"],
                "runtime_compatibility": compat["runtime_compatibility"],
                "runtime_mismatches": [],
                "runtime_compatibility_detail": compat["runtime_compatibility_detail"],
                "integrity_ok": False,
                "compatible_for_resume": False,
                "compatible_for_mixed_env_resume": False,
                "historical_code_version": code_ver,
                "completed_seeds": len(comp_runs),
                "total_seeds": len(seed_list),
                "max_ticks": m.get("max_ticks", 0),
                "manifest_path": str(mpath),
                "error": (
                    f"Campaign checksum is valid, but code_version '{code_ver}' / source_fingerprint '{fp_short}...' "
                    f"is not a recognized release revision for '{RESEARCH_CODE_VERSION}'."
                ),
            }

        return {
            "campaign_id": cid,
            "updated_at": m.get("updated_at", mpath.stat().st_mtime),
            "label": m.get("label", cid),
            "status": raw_status,
            "artifact_integrity": compat["artifact_integrity"],
            "integrity_status": "verified_historical_readonly",
            "source_compatibility": compat["source_compatibility"],
            "runtime_compatibility": compat["runtime_compatibility"],
            "runtime_mismatches": [],
            "runtime_compatibility_detail": compat["runtime_compatibility_detail"],
            "integrity_ok": True,
            "compatible_for_resume": False,
            "compatible_for_mixed_env_resume": False,
            "historical_code_version": code_ver,
            "completed_seeds": len(comp_runs),
            "total_seeds": len(seed_list),
            "max_ticks": m.get("max_ticks", 0),
            "manifest_path": str(mpath),
            "error": m.get("error")
            or (
                f"Historical {code_ver} ({compat['revision_label']}) campaign verified via manifest_sha256; "
                f"read-only archive preserved, resume blocked in {RESEARCH_CODE_VERSION}."
            ),
        }
    except Exception as exc:
        return {
            "campaign_id": cid,
            "updated_at": mpath.stat().st_mtime if mpath.exists() else 0.0,
            "label": str(m.get("label", cid)) if isinstance(m, dict) else cid,
            "status": "corrupted",
            "artifact_integrity": "corrupted",
            "integrity_status": "corrupted",
            "source_compatibility": "corrupted",
            "runtime_compatibility": "corrupted",
            "runtime_mismatches": [],
            "runtime_compatibility_detail": str(exc),
            "integrity_ok": False,
            "compatible_for_resume": False,
            "compatible_for_mixed_env_resume": False,
            "completed_seeds": 0,
            "total_seeds": 0,
            "max_ticks": 0,
            "manifest_path": str(mpath),
            "error": str(exc),
        }


def _inspect_db_path_safety(
    db_mp: Any,
    cid: str,
    permitted_root: Path,
    *,
    portable_exists: bool,
) -> tuple[bool, str | None]:
    """Verify whether a stored SQLite manifest_path attempts traversal or points outside permitted_root."""
    if not isinstance(db_mp, str) or not db_mp.strip():
        return True, None
    raw = db_mp.strip()
    is_win_style = "\\" in raw or (len(raw) >= 2 and raw[1] == ":")
    pure = PureWindowsPath(raw) if is_win_style else PurePosixPath(raw)
    if ".." in pure.parts:
        return False, "Stored manifest_path contains disallowed parent traversal ('..')."
    # If portable_root/<cid>/manifest.json does not exist locally, never follow an external file outside permitted_root
    if not portable_exists:
        try:
            cand = Path(raw)
            if cand.exists():
                resolved = cand.resolve()
                if not resolved.is_relative_to(permitted_root):
                    return (
                        False,
                        f"Stored manifest_path '{raw}' points to an external file outside permitted campaigns root.",
                    )
        except OSError:
            pass
    return True, None


def list_persisted_campaigns(
    campaigns_root: str | Path | None = None,
    db: Any = None,
    limit: int = 30,
) -> list[dict[str, Any]]:
    """Portable unified campaign discovery merging filesystem and SQLite without trusting stale DB paths/status.

    Resolves manifests safely under configured ``campaigns_root/<campaign_id>/manifest.json``,
    reconciles Windows/relocated DB records, enforces strict root containment, deduplicates by
    ``campaign_id``, and applies ordering + pagination after reconciliation.
    """
    root = (Path(campaigns_root) if campaigns_root is not None else _default_campaigns_root()).resolve()
    by_cid: dict[str, dict[str, Any]] = {}

    # 1. Authoritative filesystem scan within permitted campaigns root
    if root.exists():
        for mpath in root.glob("*/manifest.json"):
            dir_name = mpath.parent.name
            if not _is_safe_campaign_id(dir_name):
                continue
            try:
                resolved_mpath = mpath.resolve()
            except OSError:
                continue
            if not resolved_mpath.is_relative_to(root):
                continue
            inspected = _inspect_campaign_manifest_path(resolved_mpath, dir_name)
            inspected["in_database"] = False
            inspected["manifest_discovery_status"] = "filesystem"
            inspected.setdefault("stored_manifest_path", None)
            cid_key = str(inspected["campaign_id"])
            # Prefer canonical root/<cid_key>/manifest.json if both exist; otherwise record under dir_name
            if cid_key not in by_cid or resolved_mpath.parent.name == cid_key:
                by_cid[cid_key] = inspected

    # 2. Merge SQLite DB rows without trusting DB status over validated manifests and without escaping root
    if db is not None:
        try:
            db_rows = db.list_research_campaigns(limit=None)
        except TypeError:
            db_rows = db.list_research_campaigns(limit=max(limit, 500))
        for r in db_rows or []:
            cid = str(r.get("campaign_id") or "")
            raw_db_mp = r.get("manifest_path")
            if not _is_safe_campaign_id(cid):
                by_cid.setdefault(
                    cid,
                    {
                        "campaign_id": cid,
                        "updated_at": float(r.get("updated_at") or 0.0),
                        "label": str(r.get("label") or cid),
                        "status": "corrupted",
                        "artifact_integrity": "corrupted",
                        "integrity_status": "corrupted",
                        "source_compatibility": "corrupted",
                        "runtime_compatibility": "corrupted",
                        "runtime_mismatches": [],
                        "runtime_compatibility_detail": f"Unsafe campaign_id rejected: '{cid}'.",
                        "integrity_ok": False,
                        "compatible_for_resume": False,
                        "compatible_for_mixed_env_resume": False,
                        "completed_seeds": 0,
                        "total_seeds": int(r.get("total_seeds") or 0),
                        "max_ticks": int(r.get("max_ticks") or 0),
                        "manifest_path": str(root),
                        "stored_manifest_path": raw_db_mp,
                        "in_database": True,
                        "manifest_discovery_status": "path_rejected",
                        "error": f"Unsafe campaign_id '{cid}' outside permitted campaigns root.",
                    },
                )
                continue

            portable_mpath = (root / cid / "manifest.json").resolve(strict=False)
            portable_ok = portable_mpath.is_relative_to(root) and portable_mpath.exists()
            safe_path, path_err = _inspect_db_path_safety(
                raw_db_mp,
                cid,
                root,
                portable_exists=(cid in by_cid) or portable_ok,
            )
            if not safe_path:
                by_cid[cid] = {
                    "campaign_id": cid,
                    "updated_at": float(r.get("updated_at") or 0.0),
                    "label": str(r.get("label") or cid),
                    "status": "corrupted",
                    "artifact_integrity": "corrupted",
                    "integrity_status": "corrupted",
                    "source_compatibility": "corrupted",
                    "runtime_compatibility": "corrupted",
                    "runtime_mismatches": [],
                    "runtime_compatibility_detail": path_err,
                    "integrity_ok": False,
                    "compatible_for_resume": False,
                    "compatible_for_mixed_env_resume": False,
                    "completed_seeds": 0,
                    "total_seeds": int(r.get("total_seeds") or 0),
                    "max_ticks": int(r.get("max_ticks") or 0),
                    "manifest_path": str(root / cid / "manifest.json"),
                    "stored_manifest_path": raw_db_mp,
                    "in_database": True,
                    "manifest_discovery_status": "path_outside_root",
                    "error": path_err,
                }
                continue

            if not portable_mpath.is_relative_to(root):
                continue

            if cid in by_cid:
                existing = by_cid[cid]
                existing["in_database"] = True
                existing["stored_manifest_path"] = raw_db_mp
                existing["manifest_discovery_status"] = (
                    "resolved_direct"
                    if isinstance(raw_db_mp, str) and raw_db_mp == str(existing["manifest_path"])
                    else "relocated_resolved"
                )
            elif portable_mpath.exists():
                inspected = _inspect_campaign_manifest_path(portable_mpath, cid)
                inspected["in_database"] = True
                inspected["stored_manifest_path"] = raw_db_mp
                inspected["manifest_discovery_status"] = (
                    "resolved_direct"
                    if isinstance(raw_db_mp, str) and raw_db_mp == str(inspected["manifest_path"])
                    else "relocated_resolved"
                )
                by_cid[cid] = inspected
            else:
                msg = (
                    f"Campaign manifest not found under configured campaigns root '{root}' "
                    f"(database recorded '{raw_db_mp}')."
                )
                by_cid[cid] = {
                    "campaign_id": cid,
                    "updated_at": float(r.get("updated_at") or 0.0),
                    "label": str(r.get("label") or cid),
                    "status": "missing_manifest",
                    "artifact_integrity": "missing_manifest",
                    "integrity_status": "missing_manifest",
                    "source_compatibility": "unknown",
                    "runtime_compatibility": "unknown",
                    "runtime_mismatches": [],
                    "runtime_compatibility_detail": msg,
                    "integrity_ok": False,
                    "compatible_for_resume": False,
                    "compatible_for_mixed_env_resume": False,
                    "completed_seeds": int(r.get("completed_seeds") or 0),
                    "total_seeds": int(r.get("total_seeds") or 0),
                    "max_ticks": int(r.get("max_ticks") or 0),
                    "manifest_path": str(portable_mpath),
                    "stored_manifest_path": raw_db_mp,
                    "in_database": True,
                    "manifest_discovery_status": "missing_manifest",
                    "error": msg,
                }

    merged = sorted(by_cid.values(), key=lambda x: float(x.get("updated_at") or 0.0), reverse=True)
    return merged[:limit]


def research_campaign_to_csv(result: dict[str, Any]) -> str:
    """Export per-seed structured research campaign dataset as CSV."""
    runs = result.get("runs", [])
    if not runs:
        return ""
    fields = [
        "seed",
        "status",
        "partial",
        "prior_ticks_completed",
        "session_ticks_executed",
        "final_tick",
        "ticks_executed",
        "stop_reason",
        "canonical_state_hash",
        "session_wall_seconds",
        "wall_seconds",
        "session_cpu_seconds",
        "cpu_seconds",
        "session_ticks_per_second",
        "ticks_per_second",
        "final_population",
        "herbivores",
        "omnivores",
        "carnivores",
        "total_births",
        "total_deaths",
        "current_max_generation",
        "historical_max_generation",
        "genetic_diversity",
        "neural_diversity",
        "avg_completed_lifespan",
        "avg_speed",
        "avg_body_size",
        "avg_vision",
        "extinct",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for r in runs:
        writer.writerow({k: r.get(k) for k in fields})
    return buf.getvalue()
