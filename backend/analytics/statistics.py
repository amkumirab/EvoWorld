"""Validated statistical research infrastructure for paired evolutionary experiments (V4.0-alpha P0).

Provides pure-NumPy/math reference implementations (zero external SciPy runtime requirement) for:
- Paired Student's t-tests and exact two-tailed p-values via regularized incomplete beta
- Cohen's dz effect sizes with approximate Student-t confidence intervals
- Deterministic percentile bootstrap confidence intervals (explicitly labeled as percentile, not BCa)
- Wilcoxon signed-rank test (exact permutation distribution for n <= 16; tie/continuity normal approx above)
- Strict equal-length validation and seed-matched paired alignment (`align_paired_by_seed`)
- Holm-Bonferroni FWER step-down adjustment
- Benjamini-Hochberg FDR adjustment (explicitly scoped to exploratory families)
- Seed partitioning and confirmatory data-leakage prevention (`SeedPartitionPolicy`)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence
import numpy as np


class SeedLeakageError(ValueError):
    """Raised when exploratory/pilot seeds overlap confirmatory held-out seeds or contain duplicates."""


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for regularized incomplete beta I_x(a, b) (Lentz method)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Evaluate regularized incomplete beta I_x(a, b) on [0, 1] without SciPy."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_tailed_p(t_stat: float, df: int) -> float:
    """Compute exact two-tailed Student-t p-value for statistic t_stat and degrees of freedom df >= 1."""
    if df < 1:
        raise ValueError(f"Degrees of freedom must be >= 1, got {df}")
    if not math.isfinite(t_stat):
        return 1.0 if math.isnan(t_stat) else 0.0
    if t_stat == 0.0:
        return 1.0
    x = float(df) / (float(df) + float(t_stat) * float(t_stat))
    p = regularized_incomplete_beta(0.5 * float(df), 0.5, x)
    return max(0.0, min(1.0, p))


def student_t_critical_975(df: int) -> float:
    """Invert student_t_two_tailed_p(t, df) == 0.05 to machine precision for 95% two-sided CI."""
    if df < 1:
        raise ValueError(f"Degrees of freedom must be >= 1, got {df}")
    lo, hi = 1.5, 20.0
    if df == 1:
        hi = 25.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_two_tailed_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down family-wise error rate (FWER) adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    for p in p_values:
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"Invalid p-value in holm_bonferroni_adjust: {p}")
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = min(1.0, float(p_values[orig_idx]) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def benjamini_hochberg_adjust(p_values: Sequence[float], *, exploratory_ack: bool = True) -> dict[str, Any]:
    """Benjamini-Hochberg step-up false discovery rate (FDR) adjustment.

    Explicitly tagged for exploratory families; never represents confirmatory FWER proof.
    """
    m = len(p_values)
    if m == 0:
        return {"family_control": "exploratory_fdr_bh", "exploratory_only": True, "q_values": []}
    for p in p_values:
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"Invalid p-value in benjamini_hochberg_adjust: {p}")
    order = sorted(range(m), key=lambda i: p_values[i], reverse=True)
    q_vals = [0.0] * m
    running_min = 1.0
    for rev_pos, orig_idx in enumerate(order):
        rank_1based = m - rev_pos  # descending: m, m-1, ..., 1
        raw_q = min(1.0, float(p_values[orig_idx]) * m / float(rank_1based))
        running_min = min(running_min, raw_q)
        q_vals[orig_idx] = running_min
    return {
        "family_control": "exploratory_fdr_bh",
        "exploratory_only": bool(exploratory_ack),
        "q_values": q_vals,
    }


def _extract_finite_float_array(vals: Sequence[float], name: str) -> np.ndarray:
    """Validate sequence is non-bool numeric finite floats without silent coercion."""
    cleaned: list[float] = []
    for idx, v in enumerate(vals):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{name}[{idx}] must be numeric (got {type(v).__name__})")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite value in {name}[{idx}]: {v}")
        cleaned.append(fv)
    return np.asarray(cleaned, dtype=np.float64)


def align_paired_by_seed(
    series_a: dict[int, float] | Sequence[tuple[int, float]],
    series_b: dict[int, float] | Sequence[tuple[int, float]],
) -> tuple[list[float], list[float]]:
    """Deterministically align two paired arms by seed ID, rejecting duplicate seeds or incomplete pairs."""

    def _to_map(src: dict[int, float] | Sequence[tuple[int, float]], label: str) -> dict[int, float]:
        out: dict[int, float] = {}
        items = src.items() if isinstance(src, dict) else src
        for raw_seed, raw_val in items:
            if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
                raise ValueError(f"Seed key in {label} must be integer, got {type(raw_seed).__name__}")
            if raw_seed in out:
                raise ValueError(f"Duplicate seed {raw_seed} detected in {label}")
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise ValueError(f"Metric value for seed {raw_seed} in {label} must be numeric")
            fv = float(raw_val)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite metric value for seed {raw_seed} in {label}: {raw_val}")
            out[int(raw_seed)] = fv
        return out

    map_a = _to_map(series_a, "series_a")
    map_b = _to_map(series_b, "series_b")
    keys_a = set(map_a.keys())
    keys_b = set(map_b.keys())
    if keys_a != keys_b:
        missing_in_b = sorted(keys_a - keys_b)
        missing_in_a = sorted(keys_b - keys_a)
        raise ValueError(
            f"Paired seed alignment failed: mismatched pairs (missing_in_b={missing_in_b}, missing_in_a={missing_in_a})"
        )
    ordered = sorted(keys_a)
    return [map_a[s] for s in ordered], [map_b[s] for s in ordered]


def wilcoxon_signed_rank(vals_a: Sequence[float], vals_b: Sequence[float]) -> dict[str, Any]:
    """Two-sided paired Wilcoxon signed-rank test on diffs = b - a (requires equal length; zero diffs dropped)."""
    if len(vals_a) != len(vals_b):
        raise ValueError(
            f"Paired inputs in wilcoxon_signed_rank must have equal length (got {len(vals_a)} vs {len(vals_b)})"
        )
    n_pair = len(vals_a)
    if n_pair == 0:
        return {"n_effective": 0, "w_stat": None, "p_value": None, "method": "insufficient_data"}
    a = _extract_finite_float_array(vals_a, "vals_a")
    b = _extract_finite_float_array(vals_b, "vals_b")
    diffs = b - a
    nz = diffs[np.abs(diffs) > 1e-12]
    n_eff = int(nz.shape[0])
    if n_eff == 0:
        return {"n_effective": 0, "w_stat": 0.0, "p_value": 1.0, "method": "all_zero_differences"}

    abs_d = np.abs(nz)
    order = np.argsort(abs_d)
    sorted_abs = abs_d[order]
    ranks = np.empty(n_eff, dtype=np.float64)
    tie_counts: list[int] = []
    i = 0
    while i < n_eff:
        j = i + 1
        while j < n_eff and math.isclose(float(sorted_abs[j]), float(sorted_abs[i]), rel_tol=0.0, abs_tol=1e-12):
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        if j - i > 1:
            tie_counts.append(j - i)
        i = j

    w_pos = float(np.sum(ranks[nz > 0.0]))
    w_neg = float(np.sum(ranks[nz < 0.0]))
    w_stat = min(w_pos, w_neg)

    # Exact permutation distribution when n_eff <= 16 (at most 65,536 subsets) and no ties
    if n_eff <= 16 and not tie_counts:
        # DP count of sign combinations with positive sum <= s_obs or >= s_max - s_obs
        int_ranks = [int(round(r)) for r in ranks]
        total_r = sum(int_ranks)
        dp = np.zeros(total_r + 1, dtype=np.int64)
        dp[0] = 1
        for r in int_ranks:
            dp[r:] += dp[:-r]
        w_int = int(round(w_pos))
        low_tail = int(np.sum(dp[: min(w_int, total_r - w_int) + 1]))
        p_exact = min(1.0, (2.0 * low_tail) / float(1 << n_eff))
        return {
            "n_effective": n_eff,
            "w_pos": round(w_pos, 4),
            "w_neg": round(w_neg, 4),
            "w_stat": round(w_stat, 4),
            "p_value": float(p_exact),
            "method": "exact",
        }

    mean_w = 0.25 * n_eff * (n_eff + 1.0)
    var_w = (n_eff * (n_eff + 1.0) * (2.0 * n_eff + 1.0)) / 24.0
    if tie_counts:
        tie_corr = sum(t * t * t - t for t in tie_counts) / 48.0
        var_w -= tie_corr
    if var_w <= 1e-15:
        return {
            "n_effective": n_eff,
            "w_pos": round(w_pos, 4),
            "w_neg": round(w_neg, 4),
            "w_stat": round(w_stat, 4),
            "p_value": 1.0,
            "method": "degenerate_variance",
        }
    # Continuity-corrected z approximation
    z = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
    z = max(0.0, z)
    p_norm = math.erfc(z / math.sqrt(2.0))
    return {
        "n_effective": n_eff,
        "w_pos": round(w_pos, 4),
        "w_neg": round(w_neg, 4),
        "w_stat": round(w_stat, 4),
        "p_value": max(0.0, min(1.0, float(p_norm))),
        "method": "normal_approx_tie_corrected",
    }


def paired_comparison_full(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 202604,
) -> dict[str, Any]:
    """Comprehensive paired statistical comparison across independent seeds (diff = b - a)."""
    if len(vals_a) != len(vals_b):
        raise ValueError(
            f"Paired inputs in paired_comparison_full must have equal length (got {len(vals_a)} vs {len(vals_b)})"
        )
    n = len(vals_a)
    if n == 0:
        return {
            "n": 0,
            "mean_diff": None,
            "median_diff": None,
            "std_diff": None,
            "se_diff": None,
            "ci95": None,
            "ci95_low": None,
            "ci95_high": None,
            "boot_ci95_low": None,
            "boot_ci95_high": None,
            "bootstrap_ci_method": "percentile",
            "paired_t": None,
            "p_value_t": None,
            "cohens_dz": None,
            "cohens_dz_ci95": None,
            "wilcoxon_w": None,
            "wilcoxon_p": None,
            "wins_b": 0,
            "wins_a": 0,
            "ties": 0,
        }

    a = _extract_finite_float_array(vals_a, "vals_a")
    b = _extract_finite_float_array(vals_b, "vals_b")

    diffs = b - a
    mean_d = float(np.mean(diffs))
    median_d = float(np.median(diffs))
    wins_b = int(np.sum(diffs > 1e-9))
    wins_a = int(np.sum(diffs < -1e-9))
    ties = int(n - wins_b - wins_a)

    if n < 2:
        return {
            "n": n,
            "mean_diff": round(mean_d, 6),
            "median_diff": round(median_d, 6),
            "std_diff": None,
            "se_diff": None,
            "ci95": None,
            "ci95_low": None,
            "ci95_high": None,
            "boot_ci95_low": None,
            "boot_ci95_high": None,
            "paired_t": None,
            "p_value_t": None,
            "cohens_dz": None,
            "cohens_dz_ci95": None,
            "wilcoxon_w": None,
            "wilcoxon_p": None,
            "wins_b": wins_b,
            "wins_a": wins_a,
            "ties": ties,
        }

    std_d = float(np.std(diffs, ddof=1))
    se = std_d / math.sqrt(float(n))
    t_crit = student_t_critical_975(n - 1)
    ci95 = t_crit * se

    if se > 1e-12:
        t_val = mean_d / se
        p_t = student_t_two_tailed_p(t_val, n - 1)
        dz = mean_d / std_d
        # Hedges/Bonett approximation for SE of paired Cohen's dz: sqrt(1/n + dz^2 / (2n))
        dz_se = math.sqrt((1.0 / float(n)) + (dz * dz) / (2.0 * float(n)))
        dz_ci95 = (round(dz - t_crit * dz_se, 6), round(dz + t_crit * dz_se, 6))
    else:
        t_val = None
        p_t = 1.0 if abs(mean_d) <= 1e-12 else 0.0
        dz = None
        dz_ci95 = None

    # Deterministic bootstrap 95% percentile CI
    rng = np.random.Generator(np.random.PCG64(int(bootstrap_seed)))
    idx = rng.integers(0, n, size=(max(100, int(bootstrap_resamples)), n))
    boot_means = np.mean(diffs[idx], axis=1)
    boot_lo, boot_hi = np.percentile(boot_means, [2.5, 97.5])

    wx = wilcoxon_signed_rank(a, b)
    return {
        "n": n,
        "mean_diff": round(mean_d, 6),
        "median_diff": round(median_d, 6),
        "std_diff": round(std_d, 6),
        "se_diff": round(se, 6),
        "ci95": round(ci95, 6),
        "ci95_low": round(mean_d - ci95, 6),
        "ci95_high": round(mean_d + ci95, 6),
        "boot_ci95_low": round(float(boot_lo), 6),
        "boot_ci95_high": round(float(boot_hi), 6),
        "bootstrap_ci_method": "percentile",
        "paired_t": round(t_val, 6) if t_val is not None else None,
        "p_value_t": float(p_t),
        "cohens_dz": round(dz, 6) if dz is not None else None,
        "cohens_dz_ci95": list(dz_ci95) if dz_ci95 is not None else None,
        "wilcoxon_w": wx["w_stat"],
        "wilcoxon_p": wx["p_value"],
        "wilcoxon_method": wx["method"],
        "wins_b": wins_b,
        "wins_a": wins_a,
        "ties": ties,
    }


@dataclass(frozen=True, slots=True)
class SeedPartitionPolicy:
    """Enforces strict separation between exploratory/pilot seeds and confirmatory held-out seeds."""

    exploratory_seeds: tuple[int, ...]
    confirmatory_seeds: tuple[int, ...]

    def __post_init__(self) -> None:
        exp_list = [int(s) for s in self.exploratory_seeds]
        conf_list = [int(s) for s in self.confirmatory_seeds]
        if len(set(exp_list)) != len(exp_list):
            raise SeedLeakageError("Duplicate seed detected inside exploratory_seeds")
        if len(set(conf_list)) != len(conf_list):
            raise SeedLeakageError("Duplicate seed detected inside confirmatory_seeds")
        overlap = sorted(set(exp_list) & set(conf_list))
        if overlap:
            raise SeedLeakageError(
                f"Data leakage error: exploratory and confirmatory seed partitions overlap on {overlap}"
            )

    def assert_confirmatory_clean(self, eval_seeds: Sequence[int]) -> None:
        """Verify candidate confirmatory study seeds are unique and completely disjoint from exploratory seeds."""
        cand = [int(s) for s in eval_seeds]
        if not cand or len(set(cand)) != len(cand):
            raise SeedLeakageError("Confirmatory seed list must be non-empty and unique")
        overlap = sorted(set(cand) & set(self.exploratory_seeds))
        if overlap:
            raise SeedLeakageError(
                f"Confirmatory study contaminated by previously explored pilot/dev seeds: {overlap}"
            )
        foreign = sorted(set(cand) - set(self.confirmatory_seeds))
        if foreign:
            raise SeedLeakageError(
                f"Seeds {foreign} are outside the registered confirmatory held-out partition"
            )

    @classmethod
    def split_cohort(
        cls,
        *,
        prior_exploratory_seeds: Sequence[int],
        candidate_seeds: Sequence[int],
        strict_confirmatory: bool = False,
    ) -> dict[str, Any]:
        """Partition a cohort cleanly into previously explored seeds vs fresh held-out seeds."""
        exp_set = {int(s) for s in prior_exploratory_seeds}
        cand_list = [int(s) for s in candidate_seeds]
        if len(set(cand_list)) != len(cand_list):
            raise SeedLeakageError("Duplicate seed inside candidate_seeds")
        overlapping = [s for s in cand_list if s in exp_set]
        heldout = [s for s in cand_list if s not in exp_set]
        if strict_confirmatory and overlapping:
            raise SeedLeakageError(
                f"Strict confirmatory run cannot reuse previously explored seeds: {overlapping}"
            )
        return {
            "total_seeds": len(cand_list),
            "exploratory_overlap_seeds": overlapping,
            "heldout_unseen_seeds": heldout,
            "has_exploratory_leakage": bool(overlapping),
            "confirmatory_eligible": (len(heldout) >= 10 and not overlapping),
        }
