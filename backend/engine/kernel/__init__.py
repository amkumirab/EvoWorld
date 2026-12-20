"""EvoWorld V4.0-alpha P0/P0-hardened compute kernels, BLAS thread control, and execution modes."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Literal

import numpy as np


_VALID_NEURAL_KERNELS = ("python_ref", "numpy_batched")
_VALID_SPATIAL_MODES = ("dict_hash", "csr_numpy")
_COMPUTE_CONFIG_FIELDS = frozenset(
    {
        "neural_kernel",
        "spatial_index_mode",
        "incremental_spatial_index",
        "lazy_neural_telemetry",
        "single_thread_blas_in_workers",
    }
)


@dataclass(frozen=True, slots=True)
class ComputeConfig:
    """Selects reference vs optimized execution kernels without changing biological config schemas."""

    neural_kernel: Literal["python_ref", "numpy_batched"] = "python_ref"
    spatial_index_mode: Literal["dict_hash", "csr_numpy"] = "dict_hash"
    incremental_spatial_index: bool = False
    lazy_neural_telemetry: bool = False
    single_thread_blas_in_workers: bool = True

    def __post_init__(self) -> None:
        if self.neural_kernel not in _VALID_NEURAL_KERNELS:
            raise ValueError(
                f"Invalid neural_kernel '{self.neural_kernel}'; expected one of {_VALID_NEURAL_KERNELS}"
            )
        if self.spatial_index_mode not in _VALID_SPATIAL_MODES:
            raise ValueError(
                f"Invalid spatial_index_mode '{self.spatial_index_mode}'; expected one of {_VALID_SPATIAL_MODES}"
            )
        for bname in (
            "incremental_spatial_index",
            "lazy_neural_telemetry",
            "single_thread_blas_in_workers",
        ):
            val = getattr(self, bname)
            if not isinstance(val, bool):
                raise ValueError(
                    f"ComputeConfig.{bname} must be bool, got {type(val).__name__}"
                )
        if self.incremental_spatial_index and self.spatial_index_mode != "csr_numpy":
            raise ValueError(
                "ComputeConfig.incremental_spatial_index=True requires spatial_index_mode='csr_numpy'"
            )

    @classmethod
    def reference(cls) -> "ComputeConfig":
        """V3.1.6 bit-identical scientific reference execution configuration."""
        return cls()

    @classmethod
    def csr_only(cls) -> "ComputeConfig":
        """CSR spatial acceleration paired with the Python reference neural evaluator."""
        return cls(
            neural_kernel="python_ref",
            spatial_index_mode="csr_numpy",
            incremental_spatial_index=True,
            lazy_neural_telemetry=False,
            single_thread_blas_in_workers=True,
        )

    @classmethod
    def v4_fast(cls) -> "ComputeConfig":
        """V4 P0 batched NumPy neural + CSR spatial index + incremental maintenance."""
        return cls(
            neural_kernel="numpy_batched",
            spatial_index_mode="csr_numpy",
            incremental_spatial_index=True,
            lazy_neural_telemetry=True,
            single_thread_blas_in_workers=True,
        )

    @classmethod
    def from_dict(cls, data: Any) -> "ComputeConfig":
        """Strictly parse and validate a ComputeConfig mapping (rejects unknown keys/invalid types)."""
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            raise ValueError("compute_config must be a JSON object")
        extra = set(data.keys()) - _COMPUTE_CONFIG_FIELDS
        if extra:
            raise ValueError(f"Unknown ComputeConfig field(s): {sorted(extra)}")
        return cls(
            neural_kernel=data.get("neural_kernel", "python_ref"),
            spatial_index_mode=data.get("spatial_index_mode", "dict_hash"),
            incremental_spatial_index=data.get("incremental_spatial_index", False),
            lazy_neural_telemetry=data.get("lazy_neural_telemetry", False),
            single_thread_blas_in_workers=data.get("single_thread_blas_in_workers", True),
        )

    def execution_mode_label(self) -> str:
        """Human-readable deterministic execution mode classification."""
        if self == self.reference():
            return "reference"
        if self == self.csr_only():
            return "csr_only"
        if self == self.v4_fast():
            return "v4_fast"
        return "custom"

    def to_dict(self) -> dict[str, Any]:
        return {
            "neural_kernel": self.neural_kernel,
            "spatial_index_mode": self.spatial_index_mode,
            "incremental_spatial_index": self.incremental_spatial_index,
            "lazy_neural_telemetry": self.lazy_neural_telemetry,
            "single_thread_blas_in_workers": self.single_thread_blas_in_workers,
        }


_BLAS_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)


def _numpy_build_blas_info() -> dict[str, Any]:
    """Safely extract NumPy build BLAS metadata if exposed by numpy.show_config."""
    try:
        cfg = np.show_config("dicts")
        if isinstance(cfg, dict):
            deps = cfg.get("Build Dependencies", {})
            if isinstance(deps, dict):
                blas = deps.get("blas", {})
                if isinstance(blas, dict):
                    return {
                        "name": str(blas.get("name", "unknown")),
                        "version": str(blas.get("version", "unknown")),
                    }
    except Exception:
        pass
    return {"name": "unknown", "version": "unknown"}


def _probe_openblas_ctypes(set_threads: int | None = None) -> tuple[str | None, int | None]:
    """Best-effort runtime query/set of loaded OpenBLAS thread count without external dependencies."""
    import ctypes
    from pathlib import Path
    import sys

    candidates: list[Path] = []
    try:
        np_dir = Path(np.__file__).resolve().parent
        search_dirs = [np_dir / ".libs", np_dir.parent / "numpy.libs", np_dir / "libs"]
        for d in search_dirs:
            if d.exists():
                for pat in ("*openblas*.dll", "*openblas*.so*", "*openblas*.dylib"):
                    candidates.extend(sorted(d.glob(pat)))
    except Exception:
        pass

    # Also check already-loaded process image / generic handle on POSIX
    lib_handles: list[tuple[str, Any]] = []
    if os.name == "nt":
        for p in candidates:
            try:
                lib_handles.append((p.name, ctypes.WinDLL(str(p))))
            except Exception:
                continue
    else:
        for p in candidates:
            try:
                lib_handles.append((p.name, ctypes.CDLL(str(p))))
            except Exception:
                continue
        if not lib_handles:
            try:
                lib_handles.append(("process_default", ctypes.CDLL(None)))
            except Exception:
                pass

    for label, lib in lib_handles:
        for prefix in ("scipy_openblas_", "openblas_"):
            get_fn_name = f"{prefix}get_num_threads"
            set_fn_name = f"{prefix}set_num_threads"
            try:
                # Some scipy-openblas wheels suffix with 64_ (e.g. scipy_openblas_get_num_threads64_)
                for suffix in ("", "64_"):
                    gfn = getattr(lib, f"{get_fn_name}{suffix}", None)
                    if gfn is None:
                        continue
                    gfn.restype = ctypes.c_int
                    if set_threads is not None:
                        sfn = getattr(lib, f"{set_fn_name}{suffix}", None)
                        if sfn is not None:
                            sfn.argtypes = [ctypes.c_int]
                            sfn(int(set_threads))
                    cur_t = int(gfn())
                    return label, cur_t
            except Exception:
                continue
    return None, None


def get_runtime_blas_info() -> dict[str, Any]:
    """Report actual runtime BLAS backend, threadpoolctl status, path-free identity, active thread count, and env controls."""
    build_blas = _numpy_build_blas_info()
    env_vars = {var: os.environ.get(var) for var in _BLAS_ENV_VARS}
    tp_available = False
    pools: list[dict[str, Any]] = []
    active_threads: int | None = None
    runtime_lib = build_blas.get("name", "unknown")

    try:
        import threadpoolctl  # type: ignore

        tp_available = True
        info_list = threadpoolctl.threadpool_info()
        for item in info_list:
            # Strip install-specific absolute filesystem paths while keeping API/version/threading identity
            cleaned = {k: v for k, v in item.items() if k not in ("filepath", "filename")}
            pools.append(cleaned)
            if item.get("user_api") == "blas" and item.get("num_threads") is not None:
                active_threads = int(item["num_threads"])
                runtime_lib = str(item.get("internal_api") or build_blas.get("name") or runtime_lib)
    except Exception:
        pass

    if active_threads is None:
        lib_label, ob_threads = _probe_openblas_ctypes(set_threads=None)
        if ob_threads is not None:
            active_threads = ob_threads
        if lib_label and runtime_lib == "unknown":
            runtime_lib = str(lib_label)

    # Normalize away any incidental DLL/SO extension or directory components
    norm_backend = os.path.basename(str(runtime_lib or "unknown")).split(".")[0] or "unknown"
    build_ver = str(build_blas.get("version", "unknown"))
    blas_identity = {
        "backend": norm_backend,
        "version": build_ver,
        "active_num_threads": active_threads,
    }

    return {
        "blas_library": norm_backend,
        "build_blas": build_blas,
        "blas_identity": blas_identity,
        "threadpoolctl_available": tp_available,
        "threadpool_info": pools,
        "active_num_threads": active_threads,
        "env_thread_vars": env_vars,
        "single_thread_requested": all(env_vars.get(v) == "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")),
    }


def enforce_single_thread_blas() -> dict[str, Any]:
    """Prevent OpenBLAS/MKL/OMP thread oversubscription inside multi-worker campaigns and report runtime state."""
    applied: dict[str, Any] = {}
    for var in _BLAS_ENV_VARS:
        os.environ[var] = "1"
        applied[var] = "1"
    try:
        import threadpoolctl  # type: ignore

        threadpoolctl.threadpool_limits(limits=1)
    except Exception:
        _probe_openblas_ctypes(set_threads=1)
    applied["runtime_blas"] = get_runtime_blas_info()
    return applied


class scoped_blas_threads:
    """Temporarily clamp BLAS/OMP thread counts for execution and restore parent state on exit."""

    def __init__(self, single_thread: bool = True) -> None:
        self.single_thread = bool(single_thread)
        self._saved_env: dict[str, str | None] = {}
        self._saved_threads: int | None = None

    def __enter__(self) -> dict[str, Any]:
        for var in _BLAS_ENV_VARS:
            self._saved_env[var] = os.environ.get(var)
        before = get_runtime_blas_info()
        prev_t = before.get("active_num_threads")
        self._saved_threads = int(prev_t) if isinstance(prev_t, int) and prev_t >= 1 else None
        if self.single_thread:
            enforce_single_thread_blas()
        return get_runtime_blas_info()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for var, prev in self._saved_env.items():
            if prev is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = prev
        if self.single_thread and self._saved_threads is not None:
            try:
                import threadpoolctl  # type: ignore

                threadpoolctl.threadpool_limits(limits=int(self._saved_threads))
            except Exception:
                pass
            _probe_openblas_ctypes(set_threads=int(self._saved_threads))
