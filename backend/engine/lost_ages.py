"""Bounded deterministic chronicle and Extinct Lineage Archive for EvoWorld P2-B: The Lost Ages."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

_VALID_ROLES: frozenset[str] = frozenset({"herbivore", "omnivore", "carnivore"})
_VALID_DEATH_CAUSES: frozenset[str] = frozenset(
    {"starvation", "predation", "disease", "old_age", "hazard", "unknown"}
)
_VALID_BODY_SHAPES: frozenset[str] = frozenset(
    {"oval_grazer", "hex_forager", "predator_dart"}
)
_VALID_STELLAR_ERAS: frozenset[str] = frozenset(
    {"awakening", "eclipse", "collapse", "rebirth", "disabled"}
)
_MORPH_KEYS: frozenset[str] = frozenset({"ocular_crest", "chitin_shell", "thermal_mantle"})
_COMM_GAIN_KEYS: frozenset[str] = frozenset(
    {"emission_gain", "receiver_gain", "range_investment"}
)
_COMM_MEAN_KEYS: frozenset[str] = frozenset(
    {"emission_gain", "receiver_gain", "range_investment", "signals_per_tick"}
)
_SPECIMEN_GENETICS_BOUNDS: dict[str, tuple[float, float]] = {
    "movement_speed": (0.7, 7.6),
    "vision_radius": (24.5, 180.5),
    "body_size": (2.9, 16.1),
    "basal_metabolic_rate": (0.04, 0.92),
    "max_energy": (59.0, 361.0),
    "lifespan": (599.0, 6501.0),
    "aggression": (-0.01, 1.01),
    "food_preference": (-0.01, 1.01),
    "temperature_tolerance": (-5.5, 42.5),
    "disease_resistance": (-0.01, 1.01),
    "pattern_hue": (-0.2, 360.2),
}
_VALID_EVENT_KINDS: frozenset[str] = frozenset(
    {
        "stellar_era",
        "lineage_emergence",
        "lineage_extinction",
        "role_extinction",
        "global_extinction",
        "population_peak",
        "population_collapse",
        "morphology_shift",
        "communication_trend",
    }
)
_VALID_SEVERITIES: frozenset[str] = frozenset({"normal", "milestone", "crisis", "extinction"})
_PROTECTED_EVENT_KINDS: frozenset[str] = frozenset(
    {
        "global_extinction",
        "role_extinction",
        "stellar_era",
        "population_collapse",
        "population_peak",
        "morphology_shift",
        "communication_trend",
    }
)


def _req_int(v: Any, label: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"{label} must be an integer")
    if min_val is not None and v < min_val:
        raise ValueError(f"{label} ({v}) < {min_val}")
    if max_val is not None and v > max_val:
        raise ValueError(f"{label} ({v}) > {max_val}")
    return int(v)


def _req_float(v: Any, label: str, *, min_val: float | None = None, max_val: float | None = None) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{label} must be numeric")
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite value for {label}: {v}")
    if min_val is not None and f < min_val:
        raise ValueError(f"{label} ({f}) < {min_val}")
    if max_val is not None and f > max_val:
        raise ValueError(f"{label} ({f}) > {max_val}")
    return f


@dataclass(slots=True)
class WorldHistoryEvent:
    """Recorded historical event at an exact simulation tick with factual payload."""

    event_id: int
    tick: int
    kind: str
    severity: str
    title: str
    detail: str
    stellar_era: str = "disabled"
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": int(self.event_id),
            "tick": int(self.tick),
            "kind": str(self.kind),
            "severity": str(self.severity),
            "title": str(self.title),
            "detail": str(self.detail),
            "stellar_era": str(self.stellar_era),
            "data": dict(self.data),
        }

    @classmethod
    def from_dict(cls, raw: Any, *, max_tick: int) -> "WorldHistoryEvent":
        if not isinstance(raw, dict):
            raise ValueError("LostAges history event must be a JSON object")
        eid = _req_int(raw.get("event_id"), "event.event_id", min_val=1)
        tick = _req_int(raw.get("tick"), f"event[{eid}].tick", min_val=0, max_val=max_tick)
        kind = raw.get("kind")
        if not isinstance(kind, str) or kind not in _VALID_EVENT_KINDS:
            raise ValueError(f"event[{eid}] invalid kind '{kind}'")
        sev = raw.get("severity")
        if not isinstance(sev, str) or sev not in _VALID_SEVERITIES:
            raise ValueError(f"event[{eid}] invalid severity '{sev}'")
        title = raw.get("title")
        detail = raw.get("detail")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"event[{eid}] missing valid title")
        if not isinstance(detail, str) or not detail.strip():
            raise ValueError(f"event[{eid}] missing valid detail")
        era = raw.get("stellar_era", "disabled")
        if not isinstance(era, str) or era not in _VALID_STELLAR_ERAS:
            raise ValueError(f"event[{eid}] invalid stellar_era '{era}'")
        data = raw.get("data", {})
        if not isinstance(data, dict):
            raise ValueError(f"event[{eid}].data must be a JSON object")
        _validate_event_payload(eid=eid, tick=tick, kind=kind, stellar_era=era, data=data)
        return cls(
            event_id=eid,
            tick=tick,
            kind=kind,
            severity=sev,
            title=title,
            detail=detail,
            stellar_era=era,
            data=dict(data),
        )


def _validate_event_payload(
    *,
    eid: int,
    tick: int,
    kind: str,
    stellar_era: str,
    data: dict[str, Any],
) -> None:
    """Enforce strict event-kind schema and numerical invariants on historical event payloads."""
    if kind == "stellar_era":
        if "era" in data:
            if data["era"] not in _VALID_STELLAR_ERAS or data["era"] != stellar_era:
                raise ValueError(f"event[{eid}] stellar_era payload.era disagrees with event.stellar_era")
        elif "to_era" in data:
            if data["to_era"] not in _VALID_STELLAR_ERAS or data["to_era"] != stellar_era:
                raise ValueError(f"event[{eid}] stellar_era payload.to_era disagrees with event.stellar_era")
            if "from_era" in data and data["from_era"] not in _VALID_STELLAR_ERAS:
                raise ValueError(f"event[{eid}] invalid from_era '{data['from_era']}'")
        else:
            raise ValueError(f"event[{eid}] stellar_era missing 'era' or 'to_era'")
        _req_float(data.get("irradiance"), f"event[{eid}].data.irradiance", min_val=0.0, max_val=10.0)
        if "productivity" in data:
            _req_float(data["productivity"], f"event[{eid}].data.productivity", min_val=0.0, max_val=10.0)
        _req_int(data.get("cycle", 0), f"event[{eid}].data.cycle", min_val=0)
    elif kind == "lineage_emergence":
        if "lineage_id" in data:
            _req_int(data["lineage_id"], f"event[{eid}].data.lineage_id", min_val=1)
            fr = data.get("founder_role")
            if not isinstance(fr, str) or fr not in _VALID_ROLES:
                raise ValueError(f"event[{eid}].data invalid founder_role '{fr}'")
            st = data.get("strain_id")
            if not isinstance(st, str) or not st.strip():
                raise ValueError(f"event[{eid}].data invalid strain_id")
            if data.get("parent_lineage_id") is not None:
                _req_int(data["parent_lineage_id"], f"event[{eid}].data.parent_lineage_id", min_val=1)
        else:
            pop = _req_int(data.get("population"), f"event[{eid}].data.population", min_val=1)
            lcnt = _req_int(data.get("lineage_count"), f"event[{eid}].data.lineage_count", min_val=1)
            if lcnt > pop:
                raise ValueError(f"event[{eid}] lineage_count ({lcnt}) > population ({pop})")
            roles = data.get("roles")
            if not isinstance(roles, dict) or set(roles.keys()) != _VALID_ROLES:
                raise ValueError(f"event[{eid}].data.roles must contain exact role keys")
            rsum = sum(_req_int(roles[rk], f"event[{eid}].data.roles.{rk}", min_val=0) for rk in _VALID_ROLES)
            if rsum != pop:
                raise ValueError(f"event[{eid}].data.roles sum ({rsum}) != population ({pop})")
    elif kind == "lineage_extinction":
        _req_int(data.get("lineage_id"), f"event[{eid}].data.lineage_id", min_val=1)
        fr = data.get("founder_role")
        if not isinstance(fr, str) or fr not in _VALID_ROLES:
            raise ValueError(f"event[{eid}].data invalid founder_role '{fr}'")
        st = data.get("strain_id")
        if not isinstance(st, str) or not st.strip():
            raise ValueError(f"event[{eid}].data invalid strain_id")
        tm = _req_int(data.get("total_members"), f"event[{eid}].data.total_members", min_val=1)
        _req_int(data.get("max_generation"), f"event[{eid}].data.max_generation", min_val=1)
        pp = _req_int(data.get("peak_population"), f"event[{eid}].data.peak_population", min_val=1)
        if pp > tm:
            raise ValueError(f"event[{eid}] peak_population ({pp}) > total_members ({tm})")
        cod = data.get("cause_of_death")
        if not isinstance(cod, str) or cod not in _VALID_DEATH_CAUSES:
            raise ValueError(f"event[{eid}].data invalid cause_of_death '{cod}'")
        if data.get("scope") != "lineage_extinction":
            raise ValueError(f"event[{eid}].data.scope must be 'lineage_extinction'")
    elif kind == "role_extinction":
        r = data.get("role")
        if not isinstance(r, str) or r not in _VALID_ROLES:
            raise ValueError(f"event[{eid}].data invalid role '{r}'")
        _req_int(data.get("remaining_population"), f"event[{eid}].data.remaining_population", min_val=0)
        if data.get("scope") != "functional_role_extinction":
            raise ValueError(f"event[{eid}].data.scope must be 'functional_role_extinction'")
    elif kind == "global_extinction":
        _req_int(data.get("total_births"), f"event[{eid}].data.total_births", min_val=0)
        _req_int(data.get("total_deaths"), f"event[{eid}].data.total_deaths", min_val=1)
        if data.get("scope") != "global_extinction":
            raise ValueError(f"event[{eid}].data.scope must be 'global_extinction'")
    elif kind == "population_peak":
        pop = _req_int(data.get("population"), f"event[{eid}].data.population", min_val=1)
        prev = _req_int(data.get("previous_peak"), f"event[{eid}].data.previous_peak", min_val=0)
        if prev >= pop:
            raise ValueError(f"event[{eid}] population_peak previous_peak ({prev}) >= population ({pop})")
    elif kind == "population_collapse":
        fpop = _req_int(data.get("from_population"), f"event[{eid}].data.from_population", min_val=8)
        _req_int(data.get("peak_tick"), f"event[{eid}].data.peak_tick", min_val=0, max_val=tick)
        tpop = _req_int(data.get("to_population"), f"event[{eid}].data.to_population", min_val=0)
        if tpop >= fpop:
            raise ValueError(f"event[{eid}] collapse to_population ({tpop}) >= from_population ({fpop})")
        dpct = _req_float(data.get("drop_pct"), f"event[{eid}].data.drop_pct", min_val=0.0, max_val=100.0)
        exp_pct = ((fpop - tpop) / max(1, fpop)) * 100.0
        if dpct <= 0.0 or abs(dpct - exp_pct) > 0.35:
            raise ValueError(f"event[{eid}] collapse drop_pct ({dpct}) contradicts {fpop} -> {tpop}")
    elif kind == "morphology_shift":
        _req_int(data.get("sample_size"), f"event[{eid}].data.sample_size", min_val=1)
        means = data.get("means")
        deltas = data.get("deltas")
        if not isinstance(means, dict) or set(means.keys()) != _MORPH_KEYS:
            raise ValueError(f"event[{eid}].data.means must contain exact morphology keys")
        if not isinstance(deltas, dict) or set(deltas.keys()) != _MORPH_KEYS:
            raise ValueError(f"event[{eid}].data.deltas must contain exact morphology keys")
        for k in _MORPH_KEYS:
            _req_float(means[k], f"event[{eid}].data.means.{k}", min_val=0.0, max_val=1.0)
            _req_float(deltas[k], f"event[{eid}].data.deltas.{k}", min_val=-1.0, max_val=1.0)
    elif kind == "communication_trend":
        _req_int(data.get("sample_size"), f"event[{eid}].data.sample_size", min_val=1)
        means = data.get("means")
        deltas = data.get("deltas")
        if not isinstance(means, dict) or set(means.keys()) != _COMM_MEAN_KEYS:
            raise ValueError(f"event[{eid}].data.means must contain exact communication mean keys")
        if not isinstance(deltas, dict) or set(deltas.keys()) != _COMM_GAIN_KEYS:
            raise ValueError(f"event[{eid}].data.deltas must contain exact communication gain keys")
        for k in _COMM_GAIN_KEYS:
            _req_float(means[k], f"event[{eid}].data.means.{k}", min_val=0.0, max_val=1.0)
            _req_float(deltas[k], f"event[{eid}].data.deltas.{k}", min_val=-1.0, max_val=1.0)
        _req_float(means["signals_per_tick"], f"event[{eid}].data.means.signals_per_tick", min_val=0.0, max_val=1e6)


@dataclass(slots=True)
class ExtinctLineageRecord:
    """Factual preserved archive record for an extinct organism lineage."""

    lineage_id: int
    parent_lineage_id: int | None
    founder_role: str
    strain_id: str
    first_observed_tick: int
    last_observed_tick: int
    peak_population: int
    peak_population_tick: int
    total_members: int
    total_generations: int
    total_offspring: int
    cause_of_last_death: str | None
    stellar_era_at_extinction: str
    extinction_category: str = "lineage_extinction"
    last_organism_id: int | None = None
    specimen_retained: bool = False
    last_organism: dict[str, Any] | None = None
    peak_population_known: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "lineage_id": int(self.lineage_id),
            "parent_lineage_id": (
                int(self.parent_lineage_id) if self.parent_lineage_id is not None else None
            ),
            "founder_role": str(self.founder_role),
            "strain_id": str(self.strain_id),
            "first_observed_tick": int(self.first_observed_tick),
            "last_observed_tick": int(self.last_observed_tick),
            "peak_population": int(self.peak_population),
            "peak_population_tick": int(self.peak_population_tick),
            "total_members": int(self.total_members),
            "total_generations": int(self.total_generations),
            "total_offspring": int(self.total_offspring),
            "cause_of_last_death": self.cause_of_last_death,
            "stellar_era_at_extinction": str(self.stellar_era_at_extinction),
            "extinction_category": str(self.extinction_category),
            "last_organism_id": (
                int(self.last_organism_id) if self.last_organism_id is not None else None
            ),
            "specimen_retained": bool(self.specimen_retained),
            "last_organism": dict(self.last_organism) if self.last_organism is not None else None,
            "peak_population_known": bool(self.peak_population_known),
        }

    @classmethod
    def from_dict(cls, raw: Any, *, max_tick: int) -> "ExtinctLineageRecord":
        if not isinstance(raw, dict):
            raise ValueError("extinct_lineage entry must be a JSON object")
        lid = _req_int(raw.get("lineage_id"), "extinct.lineage_id", min_val=1)
        raw_plid = raw.get("parent_lineage_id")
        plid = (
            _req_int(raw_plid, f"extinct[{lid}].parent_lineage_id", min_val=1)
            if raw_plid is not None
            else None
        )
        if plid is not None and plid == lid:
            raise ValueError(f"extinct[{lid}] cannot have itself as parent_lineage_id")
        role = raw.get("founder_role")
        if not isinstance(role, str) or role not in _VALID_ROLES:
            raise ValueError(f"extinct[{lid}] invalid founder_role '{role}'")
        strain = raw.get("strain_id", "default")
        if not isinstance(strain, str) or not strain.strip():
            raise ValueError(f"extinct[{lid}] invalid strain_id")
        t0 = _req_int(raw.get("first_observed_tick"), f"extinct[{lid}].first_observed_tick", min_val=0, max_val=max_tick)
        t1 = _req_int(raw.get("last_observed_tick"), f"extinct[{lid}].last_observed_tick", min_val=t0, max_val=max_tick)
        peak_pop = _req_int(raw.get("peak_population"), f"extinct[{lid}].peak_population", min_val=1)
        peak_t = _req_int(raw.get("peak_population_tick"), f"extinct[{lid}].peak_population_tick", min_val=t0, max_val=t1)
        tot_mem = _req_int(raw.get("total_members"), f"extinct[{lid}].total_members", min_val=1)
        if peak_pop > tot_mem:
            raise ValueError(f"extinct[{lid}] peak_population ({peak_pop}) > total_members ({tot_mem})")
        tot_gen = _req_int(raw.get("total_generations"), f"extinct[{lid}].total_generations", min_val=1)
        tot_off = _req_int(raw.get("total_offspring"), f"extinct[{lid}].total_offspring", min_val=0)
        cod = raw.get("cause_of_last_death")
        if cod is not None and (not isinstance(cod, str) or cod not in _VALID_DEATH_CAUSES):
            raise ValueError(f"extinct[{lid}] invalid cause_of_last_death '{cod}'")
        era = raw.get("stellar_era_at_extinction", "disabled")
        if not isinstance(era, str) or era not in _VALID_STELLAR_ERAS:
            raise ValueError(f"extinct[{lid}] invalid stellar_era_at_extinction '{era}'")
        cat = raw.get("extinction_category", "lineage_extinction")
        if not isinstance(cat, str) or cat not in ("lineage_extinction",):
            raise ValueError(f"extinct[{lid}] invalid extinction_category '{cat}'")
        peak_known = raw.get("peak_population_known", True)
        if not isinstance(peak_known, bool):
            raise ValueError(f"extinct[{lid}].peak_population_known must be boolean")
        raw_loid = raw.get("last_organism_id")
        loid = _req_int(raw_loid, f"extinct[{lid}].last_organism_id", min_val=1) if raw_loid is not None else None
        spec_ret = raw.get("specimen_retained", False)
        if not isinstance(spec_ret, bool):
            raise ValueError(f"extinct[{lid}].specimen_retained must be boolean")
        raw_org = raw.get("last_organism")
        if not spec_ret and raw_org is not None:
            raise ValueError(f"extinct[{lid}] carries last_organism while specimen_retained=False")
        if spec_ret:
            if not isinstance(raw_org, dict) or loid is None:
                raise ValueError(f"extinct[{lid}] specimen_retained=True requires valid last_organism and last_organism_id")
            _validate_specimen_payload(
                lid=lid,
                loid=loid,
                raw_org=raw_org,
                t0=t0,
                t1=t1,
                tot_gen=tot_gen,
                tot_off=tot_off,
                max_tick=max_tick,
                expected_strain=strain,
                expected_cod=cod,
            )
        return cls(
            lineage_id=lid,
            parent_lineage_id=plid,
            founder_role=role,
            strain_id=strain,
            first_observed_tick=t0,
            last_observed_tick=t1,
            peak_population=peak_pop,
            peak_population_tick=peak_t,
            total_members=tot_mem,
            total_generations=tot_gen,
            total_offspring=tot_off,
            cause_of_last_death=cod,
            stellar_era_at_extinction=era,
            extinction_category=cat,
            last_organism_id=loid,
            specimen_retained=spec_ret,
            last_organism=dict(raw_org) if raw_org is not None else None,
            peak_population_known=peak_known,
        )


def _validate_specimen_payload(
    *,
    lid: int,
    loid: int,
    raw_org: dict[str, Any],
    t0: int,
    t1: int,
    tot_gen: int,
    tot_off: int,
    max_tick: int,
    expected_strain: str | None = None,
    expected_cod: str | None = None,
) -> None:
    """Strictly validate archived specimen identity, death tick, genetics, phenotype consistency, and render payload."""
    oid = _req_int(raw_org.get("id"), f"extinct[{lid}].last_organism.id", min_val=1)
    if oid != loid:
        raise ValueError(f"extinct[{lid}] last_organism.id ({oid}) != last_organism_id ({loid})")
    spec_gen = _req_int(raw_org.get("generation"), f"extinct[{lid}].last_organism.generation", min_val=1, max_val=tot_gen)
    spec_age = _req_int(raw_org.get("age"), f"extinct[{lid}].last_organism.age", min_val=0)
    spec_role = raw_org.get("role")
    if not isinstance(spec_role, str) or spec_role not in _VALID_ROLES:
        raise ValueError(f"extinct[{lid}].last_organism invalid role '{spec_role}'")
    spec_strain = raw_org.get("strain_id")
    if not isinstance(spec_strain, str) or not spec_strain.strip():
        raise ValueError(f"extinct[{lid}].last_organism invalid strain_id")
    if expected_strain is not None and spec_strain != expected_strain:
        raise ValueError(
            f"extinct[{lid}].last_organism.strain_id ('{spec_strain}') contradicts lineage strain ('{expected_strain}')"
        )
    spec_cod = raw_org.get("cause_of_death")
    if spec_cod is not None and (not isinstance(spec_cod, str) or spec_cod not in _VALID_DEATH_CAUSES):
        raise ValueError(f"extinct[{lid}].last_organism invalid cause_of_death '{spec_cod}'")
    if expected_cod is not None and spec_cod != expected_cod:
        raise ValueError(
            f"extinct[{lid}].last_organism.cause_of_death ('{spec_cod}') contradicts cause_of_last_death ('{expected_cod}')"
        )
    spec_dt = raw_org.get("death_tick")
    dt = _req_int(spec_dt, f"extinct[{lid}].last_organism.death_tick", min_val=t0, max_val=max_tick)
    if dt != t1:
        raise ValueError(
            f"extinct[{lid}].last_organism.death_tick ({dt}) disagrees with last_observed_tick ({t1})"
        )
    spec_off = _req_int(raw_org.get("offspring_count"), f"extinct[{lid}].last_organism.offspring_count", min_val=0)
    if spec_off > tot_off:
        raise ValueError(f"extinct[{lid}].last_organism.offspring_count ({spec_off}) > lineage total_offspring ({tot_off})")

    gen_d = raw_org.get("genetics")
    if not isinstance(gen_d, dict) or not gen_d:
        raise ValueError(f"extinct[{lid}].last_organism.genetics must be a non-empty object")
    missing_g = set(_SPECIMEN_GENETICS_BOUNDS.keys()) - set(gen_d.keys())
    if missing_g:
        raise ValueError(f"extinct[{lid}].last_organism.genetics missing required trait(s): {sorted(missing_g)}")
    for gk, (gmin, gmax) in _SPECIMEN_GENETICS_BOUNDS.items():
        _req_float(gen_d[gk], f"extinct[{lid}].last_organism.genetics.{gk}", min_val=gmin, max_val=gmax)

    rend = raw_org.get("render")
    if not isinstance(rend, dict):
        raise ValueError(f"extinct[{lid}].last_organism.render must be a JSON object")
    req_render = {
        "id", "x", "y", "vx", "vy", "r", "role", "strain", "e", "me", "h", "mh",
        "age", "gen", "lin", "st", "inf", "vr", "spd", "shp", "elg", "cr", "jaw",
        "fin", "arm", "hue", "trl",
    }
    missing_r = req_render - set(rend.keys())
    if missing_r:
        raise ValueError(f"extinct[{lid}].last_organism.render missing field(s): {sorted(missing_r)}")
    if _req_int(rend["id"], f"extinct[{lid}].render.id", min_val=1) != oid:
        raise ValueError(f"extinct[{lid}].last_organism.render.id contradicts specimen id")
    if _req_int(rend["lin"], f"extinct[{lid}].render.lin", min_val=1) != lid:
        raise ValueError(f"extinct[{lid}].last_organism.render.lin contradicts lineage_id {lid}")
    if _req_int(rend["gen"], f"extinct[{lid}].render.gen", min_val=1) != spec_gen:
        raise ValueError(f"extinct[{lid}].last_organism.render.gen contradicts specimen generation")
    if _req_int(rend["age"], f"extinct[{lid}].render.age", min_val=0) != spec_age:
        raise ValueError(f"extinct[{lid}].last_organism.render.age contradicts specimen age")
    if rend["role"] != spec_role:
        raise ValueError(f"extinct[{lid}].last_organism.render.role contradicts specimen role")
    if not isinstance(rend["strain"], str) or not rend["strain"].strip():
        raise ValueError(f"extinct[{lid}].last_organism.render.strain must be non-empty string")
    if rend["strain"] != spec_strain:
        raise ValueError(f"extinct[{lid}].last_organism.render.strain contradicts specimen strain_id")
    if not isinstance(rend["inf"], bool):
        raise ValueError(f"extinct[{lid}].last_organism.render.inf must be boolean")
    if not isinstance(rend["st"], str) or not isinstance(rend["shp"], str) or rend["shp"] not in _VALID_BODY_SHAPES:
        raise ValueError(f"extinct[{lid}].last_organism.render invalid st/shp")
    _req_float(rend["x"], f"extinct[{lid}].render.x", min_val=0.0, max_val=1e5)
    _req_float(rend["y"], f"extinct[{lid}].render.y", min_val=0.0, max_val=1e5)
    _req_float(rend["vx"], f"extinct[{lid}].render.vx", min_val=-1e4, max_val=1e4)
    _req_float(rend["vy"], f"extinct[{lid}].render.vy", min_val=-1e4, max_val=1e4)
    _req_float(rend["r"], f"extinct[{lid}].render.r", min_val=0.1, max_val=200.0)
    _req_float(rend["me"], f"extinct[{lid}].render.me", min_val=1.0, max_val=5000.0)
    _req_float(rend["mh"], f"extinct[{lid}].render.mh", min_val=1.0, max_val=5000.0)
    _req_float(rend["e"], f"extinct[{lid}].render.e", min_val=-1e4, max_val=5000.0)
    _req_float(rend["h"], f"extinct[{lid}].render.h", min_val=-1e4, max_val=5000.0)
    _req_float(rend["vr"], f"extinct[{lid}].render.vr", min_val=0.0, max_val=1000.0)
    _req_float(rend["spd"], f"extinct[{lid}].render.spd", min_val=0.0, max_val=100.0)
    _req_float(rend["elg"], f"extinct[{lid}].render.elg", min_val=0.1, max_val=10.0)
    _req_float(rend["cr"], f"extinct[{lid}].render.cr", min_val=0.0, max_val=5.0)
    _req_float(rend["jaw"], f"extinct[{lid}].render.jaw", min_val=0.0, max_val=5.0)
    _req_float(rend["fin"], f"extinct[{lid}].render.fin", min_val=0.0, max_val=5.0)
    _req_float(rend["arm"], f"extinct[{lid}].render.arm", min_val=0.0, max_val=1.0)
    _req_float(rend["hue"], f"extinct[{lid}].render.hue", min_val=-0.2, max_val=360.2)
    for rk in ("oc", "ch", "th"):
        if rk in rend:
            _req_float(rend[rk], f"extinct[{lid}].render.{rk}", min_val=0.0, max_val=1.0)
    if not isinstance(rend["trl"], list):
        raise ValueError(f"extinct[{lid}].last_organism.render.trl must be a list")
    for pt_idx, pt in enumerate(rend["trl"]):
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError(f"extinct[{lid}].render.trl[{pt_idx}] invalid coordinate pair")
        _req_float(pt[0], f"extinct[{lid}].render.trl[{pt_idx}][0]", min_val=0.0, max_val=1e5)
        _req_float(pt[1], f"extinct[{lid}].render.trl[{pt_idx}][1]", min_val=0.0, max_val=1e5)

    for sub_k, traits in (
        ("morphology", ("ocular_crest", "chitin_shell", "thermal_mantle")),
        ("communication", ("emission_gain", "receiver_gain", "range_investment")),
    ):
        sub_d = raw_org.get(sub_k)
        if sub_d is not None:
            if not isinstance(sub_d, dict) or set(sub_d.keys()) != set(traits):
                raise ValueError(f"extinct[{lid}].last_organism.{sub_k} must match exact keys {traits}")
            for tk in traits:
                _req_float(sub_d[tk], f"extinct[{lid}].last_organism.{sub_k}.{tk}", min_val=0.0, max_val=1.0)

    cstats = raw_org.get("comm_stats")
    if raw_org.get("communication") is None and cstats is not None:
        raise ValueError(f"extinct[{lid}].last_organism carries comm_stats while communication genotype is null")
    if cstats is not None:
        if not isinstance(cstats, dict):
            raise ValueError(f"extinct[{lid}].last_organism.comm_stats must be an object or null")
        _req_int(cstats.get("signals_emitted_count"), f"extinct[{lid}].comm_stats.signals_emitted_count", min_val=0)
        _req_int(cstats.get("signals_received_count"), f"extinct[{lid}].comm_stats.signals_received_count", min_val=0)
        _req_float(cstats.get("comm_energy_spent_total"), f"extinct[{lid}].comm_stats.comm_energy_spent_total", min_val=0.0)

    # Cross-validate genotype -> derived phenotype / render consistency (prevents fabricated gene edits on evicted specimens)
    g_fp = float(gen_d["food_preference"])
    g_bs = float(gen_d["body_size"])
    g_spd = float(gen_d["movement_speed"])
    g_vr = float(gen_d["vision_radius"])
    g_agg = float(gen_d["aggression"])
    g_me = float(gen_d["max_energy"])
    g_hue = float(gen_d["pattern_hue"])

    if spec_role == "herbivore" and g_fp > 0.352:
        raise ValueError(f"extinct[{lid}] specimen role 'herbivore' contradicts food_preference ({g_fp})")
    if spec_role == "carnivore" and g_fp < 0.648:
        raise ValueError(f"extinct[{lid}] specimen role 'carnivore' contradicts food_preference ({g_fp})")
    if spec_role == "omnivore" and (g_fp < 0.348 or g_fp > 0.652):
        raise ValueError(f"extinct[{lid}] specimen role 'omnivore' contradicts food_preference ({g_fp})")

    expected_shp = (
        "predator_dart" if spec_role == "carnivore" else ("hex_forager" if spec_role == "omnivore" else "oval_grazer")
    )
    if rend["shp"] != expected_shp:
        raise ValueError(f"extinct[{lid}] render.shp ('{rend['shp']}') contradicts role '{spec_role}'")
    if abs(float(rend["r"]) - g_bs) > 0.025:
        raise ValueError(f"extinct[{lid}] render.r ({rend['r']}) contradicts genetics.body_size ({g_bs})")
    if abs(float(rend["vr"]) - g_vr) > 0.15:
        raise ValueError(f"extinct[{lid}] render.vr ({rend['vr']}) contradicts genetics.vision_radius ({g_vr})")
    exp_mh = 45.0 + g_bs * 10.5
    if abs(float(rend["mh"]) - exp_mh) > 0.2:
        raise ValueError(f"extinct[{lid}] render.mh ({rend['mh']}) contradicts body_size max_health ({exp_mh:.2f})")
    exp_me = min(g_me, 140.0 + g_bs * 22.0)
    if abs(float(rend["me"]) - exp_me) > 0.25:
        raise ValueError(f"extinct[{lid}] render.me ({rend['me']}) contradicts genetics max_energy ({exp_me:.2f})")
    exp_jaw = min(1.0, max(0.15, 0.2 + 0.5 * g_fp + 0.3 * g_agg))
    if abs(float(rend["jaw"]) - exp_jaw) > 0.025:
        raise ValueError(
            f"extinct[{lid}] render.jaw ({rend['jaw']}) contradicts genetics food_preference/aggression ({exp_jaw:.3f})"
        )
    exp_cr = min(1.0, max(0.1, (g_vr - 25.0) / 155.0))
    if abs(float(rend["cr"]) - exp_cr) > 0.025:
        raise ValueError(f"extinct[{lid}] render.cr ({rend['cr']}) contradicts genetics.vision_radius ({exp_cr:.3f})")
    exp_fin = min(1.0, max(0.1, (g_spd - 0.8) / 6.7))
    if abs(float(rend["fin"]) - exp_fin) > 0.025:
        raise ValueError(f"extinct[{lid}] render.fin ({rend['fin']}) contradicts genetics.movement_speed ({exp_fin:.3f})")
    exp_elg = min(1.75, max(0.9, 0.95 + (g_spd / max(3.0, g_bs)) * 0.55))
    if abs(float(rend["elg"]) - exp_elg) > 0.025:
        raise ValueError(f"extinct[{lid}] render.elg ({rend['elg']}) contradicts genetics speed/size ({exp_elg:.3f})")
    if abs(float(rend["hue"]) - round(g_hue % 360.0, 1)) > 0.2 and abs(float(rend["hue"]) - round(g_hue, 1)) > 0.2:
        raise ValueError(f"extinct[{lid}] render.hue ({rend['hue']}) contradicts genetics.pattern_hue ({g_hue})")

    morph_d = raw_org.get("morphology")
    if isinstance(morph_d, dict):
        for rk, mk in (("oc", "ocular_crest"), ("ch", "chitin_shell"), ("th", "thermal_mantle")):
            if rk in rend and abs(float(rend[rk]) - float(morph_d[mk])) > 0.01:
                raise ValueError(
                    f"extinct[{lid}] render.{rk} ({rend[rk]}) contradicts morphology.{mk} ({morph_d[mk]})"
                )


def capture_organism_specimen(org: Any) -> dict[str, Any]:
    """Capture an honest, non-fabricated snapshot of a dying organism's traits & morphology render."""
    render_dict = org.to_render_dict()
    morph_dict = org.genome.morphology.to_dict() if org.genome.morphology is not None else None
    comm_dict = org.genome.communication.to_dict() if org.genome.communication is not None else None
    comm_stats = (
        {
            "signals_emitted_count": int(org.signals_emitted_count),
            "signals_received_count": int(org.signals_received_count),
            "comm_energy_spent_total": round(float(org.comm_energy_spent_total), 4),
        }
        if org.genome.communication is not None
        else None
    )
    return {
        "id": int(org.id),
        "generation": int(org.generation),
        "age": int(org.age),
        "role": str(org.phenotype.role),
        "strain_id": str(org.strain_id),
        "cause_of_death": org.cause_of_death,
        "death_tick": int(org.death_tick) if org.death_tick is not None else None,
        "offspring_count": int(org.offspring_count),
        "render": render_dict,
        "genetics": {
            "movement_speed": round(float(org.genome.movement_speed), 3),
            "vision_radius": round(float(org.genome.vision_radius), 2),
            "body_size": round(float(org.genome.body_size), 3),
            "basal_metabolic_rate": round(float(org.genome.basal_metabolic_rate), 3),
            "max_energy": round(float(org.genome.max_energy), 1),
            "lifespan": round(float(org.genome.lifespan), 1),
            "aggression": round(float(org.genome.aggression), 3),
            "food_preference": round(float(org.genome.food_preference), 3),
            "temperature_tolerance": round(float(org.genome.temperature_tolerance), 2),
            "disease_resistance": round(float(org.genome.disease_resistance), 3),
            "pattern_hue": round(float(org.genome.pattern_hue), 1),
        },
        "morphology": morph_dict,
        "communication": comm_dict,
        "comm_stats": comm_stats,
    }


@dataclass
class WorldHistoryArchive:
    """Bounded chronological chronicle of simulation history and extinct lineages."""

    max_events: int = 800
    max_extinct_lineages: int = 300
    next_event_id: int = 1
    events: list[WorldHistoryEvent] = field(default_factory=list)
    extinct_lineages: list[ExtinctLineageRecord] = field(default_factory=list)
    _extinct_lineage_ids: set[int] = field(default_factory=set, repr=False)

    # Deterministic state trackers (saved & restored verbatim for exact continuation)
    last_stellar_era: str = "disabled"
    last_stellar_segment: int = -1
    prev_role_counts: dict[str, int] = field(
        default_factory=lambda: {"herbivore": 0, "omnivore": 0, "carnivore": 0}
    )
    peak_population_seen: int = 0
    peak_population_tick: int = 0
    last_peak_event_pop: int = 0
    last_peak_event_tick: int = 0
    wave_peak_pop: int = 0
    wave_peak_tick: int = 0
    in_collapse_wave: bool = False
    morph_baseline: dict[str, float] | None = None
    comm_baseline: dict[str, float] | None = None
    migrated_empty: bool = False
    peak_population_known: bool = True
    baseline_tick: int | None = None

    def record_event(
        self,
        *,
        tick: int,
        kind: str,
        severity: str,
        title: str,
        detail: str,
        stellar_era: str,
        data: dict[str, Any] | None = None,
    ) -> WorldHistoryEvent:
        ev = WorldHistoryEvent(
            event_id=self.next_event_id,
            tick=int(tick),
            kind=kind,
            severity=severity,
            title=title,
            detail=detail,
            stellar_era=str(stellar_era),
            data=dict(data or {}),
        )
        self.next_event_id += 1
        self.events.append(ev)
        self._enforce_event_bound()
        return ev

    def _enforce_event_bound(self) -> None:
        if len(self.events) <= self.max_events:
            return
        # Drop oldest routine event first so major stellar/collapse/extinction landmarks stay intact
        drop_idx = next(
            (i for i, e in enumerate(self.events) if e.kind not in _PROTECTED_EVENT_KINDS),
            0,
        )
        self.events.pop(drop_idx)

    def record_extinct_lineage(
        self,
        *,
        lin: Any,
        last_org: Any,
        extinct_tick: int,
        stellar_era: str,
    ) -> ExtinctLineageRecord | None:
        lid = int(lin.lineage_id)
        if lid in self._extinct_lineage_ids:
            return None
        self._extinct_lineage_ids.add(lid)
        specimen = capture_organism_specimen(last_org) if last_org is not None else None
        rec = ExtinctLineageRecord(
            lineage_id=lid,
            parent_lineage_id=lin.parent_lineage_id,
            founder_role=str(lin.founder_role),
            strain_id=str(lin.strain_id),
            first_observed_tick=int(lin.founded_tick),
            last_observed_tick=int(extinct_tick),
            peak_population=max(1, int(lin.peak_population)),
            peak_population_tick=max(int(lin.founded_tick), min(int(extinct_tick), int(lin.peak_population_tick))),
            total_members=max(1, int(lin.total_members)),
            total_generations=max(1, int(lin.max_generation)),
            total_offspring=max(0, int(lin.total_offspring)),
            cause_of_last_death=last_org.cause_of_death if last_org is not None else None,
            stellar_era_at_extinction=str(stellar_era),
            extinction_category="lineage_extinction",
            last_organism_id=int(last_org.id) if last_org is not None else None,
            specimen_retained=specimen is not None,
            last_organism=specimen,
            peak_population_known=bool(getattr(lin, "peak_population_known", True)),
        )
        self.extinct_lineages.append(rec)
        if len(self.extinct_lineages) > self.max_extinct_lineages:
            # Prefer retaining shallow/single-member eviction first, preserving multi-generation clades longer
            evict_idx = next(
                (i for i, r in enumerate(self.extinct_lineages) if r.total_members <= 1),
                0,
            )
            self.extinct_lineages.pop(evict_idx)
        return rec

    def bootstrap_world_start(self, world: Any) -> None:
        """Record factual initial state baselines at tick 0 cleanly without invented history."""
        era_info = world.env.stellar.evaluate_current()
        era = str(era_info.get("current_era", "disabled")) if world.env.stellar.enabled else "disabled"
        seg_idx = int(era_info.get("era_index", 0)) if world.env.stellar.enabled else -1
        self.last_stellar_era = era
        self.last_stellar_segment = seg_idx

        role_counts = {"herbivore": 0, "omnivore": 0, "carnivore": 0}
        for o in world.organisms:
            role_counts[o.phenotype.role] = role_counts.get(o.phenotype.role, 0) + 1
        self.prev_role_counts = role_counts

        pop0 = len(world.organisms)
        self.peak_population_seen = pop0
        self.peak_population_tick = world.tick
        self.last_peak_event_pop = pop0
        self.last_peak_event_tick = world.tick
        self.wave_peak_pop = pop0
        self.wave_peak_tick = world.tick

        if world.env.stellar.enabled:
            self.record_event(
                tick=world.tick,
                kind="stellar_era",
                severity="normal",
                title=f"Stellar Dawn: {era_info.get('era_label', era)}",
                detail=f"Initial stellar regime '{era}' initialized (irradiance {era_info.get('stellar_irradiance', 1.0):.2f}x).",
                stellar_era=era,
                data={"era": era, "irradiance": float(era_info.get("stellar_irradiance", 1.0)), "cycle": int(era_info.get("cycle_number", 1))},
            )

        if pop0 > 0:
            self.record_event(
                tick=world.tick,
                kind="lineage_emergence",
                severity="normal",
                title=f"Founding Clades Emerged ({len(world.lineages)} lineages)",
                detail=(
                    f"{pop0} founder organisms colonized the ecosystem "
                    f"(H:{role_counts['herbivore']} · O:{role_counts['omnivore']} · C:{role_counts['carnivore']})."
                ),
                stellar_era=era,
                data={"population": pop0, "lineage_count": len(world.lineages), "roles": dict(role_counts)},
            )

        if world.config.morphology.enabled and world.organisms:
            self.morph_baseline = self._measure_morphology_means(world.organisms)
        if world.config.communication.enabled and world.organisms:
            self.comm_baseline = self._measure_comm_means(world.organisms, world.env.comm.last_tick_emitted_count)

    @staticmethod
    def _measure_morphology_means(orgs: list[Any]) -> dict[str, float]:
        morphs = [o.genome.morphology for o in orgs if o.genome.morphology is not None]
        if not morphs:
            return {"ocular_crest": 0.0, "chitin_shell": 0.0, "thermal_mantle": 0.0}
        n = float(len(morphs))
        return {
            "ocular_crest": round(sum(m.ocular_crest for m in morphs) / n, 4),
            "chitin_shell": round(sum(m.chitin_shell for m in morphs) / n, 4),
            "thermal_mantle": round(sum(m.thermal_mantle for m in morphs) / n, 4),
        }

    @staticmethod
    def _measure_comm_means(orgs: list[Any], signals_tick: int) -> dict[str, float]:
        comms = [o.genome.communication for o in orgs if o.genome.communication is not None]
        if not comms:
            return {
                "emission_gain": 0.0,
                "receiver_gain": 0.0,
                "range_investment": 0.0,
                "signals_per_tick": float(signals_tick),
            }
        n = float(len(comms))
        return {
            "emission_gain": round(sum(c.emission_gain for c in comms) / n, 4),
            "receiver_gain": round(sum(c.receiver_gain for c in comms) / n, 4),
            "range_investment": round(sum(c.range_investment for c in comms) / n, 4),
            "signals_per_tick": float(signals_tick),
        }

    def observe_tick(self, world: Any) -> None:
        """Record factual end-of-tick transitions cleanly without fabricated events."""
        tick = int(world.tick)
        era_info = world.env.stellar.evaluate_current()
        era = str(era_info.get("current_era", "disabled")) if world.env.stellar.enabled else "disabled"

        # 1. Stellar era transitions
        if world.env.stellar.enabled:
            seg_idx = int(era_info.get("era_index", 0))
            if era != self.last_stellar_era or seg_idx != self.last_stellar_segment:
                sev = "crisis" if era == "collapse" else ("milestone" if era == "rebirth" else "normal")
                self.record_event(
                    tick=tick,
                    kind="stellar_era",
                    severity=sev,
                    title=f"Era Shift: {self.last_stellar_era.title()} -> {era_info.get('era_label', era)}",
                    detail=(
                        f"Cycle {int(era_info.get('cycle_number', 1))}: transitioned to {era} "
                        f"(irradiance {float(era_info.get('stellar_irradiance', 1.0)):.2f}x, "
                        f"productivity {float(era_info.get('stellar_productivity', 1.0)):.2f}x)."
                    ),
                    stellar_era=era,
                    data={
                        "from_era": self.last_stellar_era,
                        "to_era": era,
                        "cycle": int(era_info.get("cycle_number", 1)),
                        "irradiance": round(float(era_info.get("stellar_irradiance", 1.0)), 4),
                        "productivity": round(float(era_info.get("stellar_productivity", 1.0)), 4),
                    },
                )
                self.last_stellar_era = era
                self.last_stellar_segment = seg_idx

        # 2. Trophic species-role extinctions vs global biosphere extinction
        role_counts = {"herbivore": 0, "omnivore": 0, "carnivore": 0}
        for o in world.organisms:
            role_counts[o.phenotype.role] = role_counts.get(o.phenotype.role, 0) + 1
        pop = len(world.organisms)

        for rname in ("herbivore", "omnivore", "carnivore"):
            if self.prev_role_counts.get(rname, 0) > 0 and role_counts[rname] == 0:
                self.record_event(
                    tick=tick,
                    kind="role_extinction",
                    severity="extinction",
                    title=f"Role Extirpated: All {rname.title()}s Lost",
                    detail=f"Last remaining {rname} organisms died at tick {tick} (remaining biosphere population: {pop}).",
                    stellar_era=era,
                    data={"role": rname, "remaining_population": pop, "scope": "functional_role_extinction"},
                )

        if sum(self.prev_role_counts.values()) > 0 and pop == 0:
            self.record_event(
                tick=tick,
                kind="global_extinction",
                severity="extinction",
                title=f"Global Extinction at Tick {tick}",
                detail=f"All living organisms perished after {tick} ticks (total births: {world.total_births}, total deaths: {world.total_deaths}).",
                stellar_era=era,
                data={"total_births": world.total_births, "total_deaths": world.total_deaths, "scope": "global_extinction"},
            )
        self.prev_role_counts = role_counts

        # 3. Population peak & collapse wave tracking
        if pop > self.peak_population_seen:
            self.peak_population_seen = pop
            self.peak_population_tick = tick
            if (
                pop >= max(self.last_peak_event_pop + 10, int(round(self.last_peak_event_pop * 1.15)))
                and (tick - self.last_peak_event_tick) >= 15
            ):
                self.record_event(
                    tick=tick,
                    kind="population_peak",
                    severity="milestone",
                    title=f"Biosphere Peak: {pop} Organisms",
                    detail=f"Living population reached a new ecosystem peak of {pop} (previous milestone {self.last_peak_event_pop}).",
                    stellar_era=era,
                    data={"population": pop, "previous_peak": self.last_peak_event_pop},
                )
                self.last_peak_event_pop = pop
                self.last_peak_event_tick = tick

        if pop >= self.wave_peak_pop:
            self.wave_peak_pop = pop
            self.wave_peak_tick = tick
            if self.in_collapse_wave:
                self.in_collapse_wave = False
        else:
            if self.in_collapse_wave and self.wave_peak_pop > 0 and pop >= int(math.ceil(0.85 * self.wave_peak_pop)):
                self.in_collapse_wave = False
                self.wave_peak_pop = pop
                self.wave_peak_tick = tick
            elif (
                not self.in_collapse_wave
                and self.wave_peak_pop >= 8
                and (self.wave_peak_pop - pop) >= max(8, int(round(0.35 * self.wave_peak_pop)))
                and (pop == 0 or pop <= int(math.floor(0.65 * self.wave_peak_pop)))
            ):
                drop_pct = round(((self.wave_peak_pop - pop) / max(1, self.wave_peak_pop)) * 100.0, 1)
                self.record_event(
                    tick=tick,
                    kind="population_collapse",
                    severity="crisis",
                    title=f"Demographic Collapse (-{drop_pct:.0f}%)",
                    detail=(
                        f"Living population fell from {self.wave_peak_pop} (T={self.wave_peak_tick}) "
                        f"to {pop} at T={tick}."
                    ),
                    stellar_era=era,
                    data={
                        "from_population": self.wave_peak_pop,
                        "peak_tick": self.wave_peak_tick,
                        "to_population": pop,
                        "drop_pct": drop_pct,
                    },
                )
                self.in_collapse_wave = True

        # 4. Periodic measured morphology & communication trends (every 50 ticks, factual delta only)
        if pop > 0 and tick > 0 and tick % 50 == 0:
            if world.config.morphology.enabled:
                cur_m = self._measure_morphology_means(world.organisms)
                if self.morph_baseline is None:
                    self.morph_baseline = cur_m
                else:
                    diffs = {
                        k: round(cur_m[k] - self.morph_baseline.get(k, 0.0), 4)
                        for k in ("ocular_crest", "chitin_shell", "thermal_mantle")
                    }
                    max_k = max(diffs, key=lambda k: abs(diffs[k]))
                    if abs(diffs[max_k]) >= 0.05:
                        self.record_event(
                            tick=tick,
                            kind="morphology_shift",
                            severity="milestone",
                            title=f"Morphology Shift ({max_k.replace('_', ' ').title()})",
                            detail=(
                                f"Mean {max_k} shifted by {diffs[max_k]:+.3f} "
                                f"(Ocular {cur_m['ocular_crest']:.3f}, Chitin {cur_m['chitin_shell']:.3f}, Mantle {cur_m['thermal_mantle']:.3f}; n={pop})."
                            ),
                            stellar_era=era,
                            data={"means": cur_m, "deltas": diffs, "sample_size": pop},
                        )
                        self.morph_baseline = cur_m

            if world.config.communication.enabled:
                cur_c = self._measure_comm_means(world.organisms, world.env.comm.last_tick_emitted_count)
                if self.comm_baseline is None:
                    self.comm_baseline = cur_c
                else:
                    dg = {
                        k: round(cur_c[k] - self.comm_baseline.get(k, 0.0), 4)
                        for k in ("emission_gain", "receiver_gain", "range_investment")
                    }
                    max_gk = max(dg, key=lambda k: abs(dg[k]))
                    ds = cur_c["signals_per_tick"] - self.comm_baseline.get("signals_per_tick", 0.0)
                    if abs(dg[max_gk]) >= 0.04 or abs(ds) >= max(8.0, 0.5 * max(1.0, self.comm_baseline.get("signals_per_tick", 0.0))):
                        self.record_event(
                            tick=tick,
                            kind="communication_trend",
                            severity="milestone",
                            title=f"Signaling Shift ({max_gk.replace('_', ' ').title()})",
                            detail=(
                                f"Measured population comm delta: {max_gk}={dg[max_gk]:+.3f}, "
                                f"signals/tick={int(cur_c['signals_per_tick'])} (n={pop})."
                            ),
                            stellar_era=era,
                            data={"means": cur_c, "deltas": dg, "sample_size": pop},
                        )
                        self.comm_baseline = cur_c

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_events": int(self.max_events),
            "max_extinct_lineages": int(self.max_extinct_lineages),
            "next_event_id": int(self.next_event_id),
            "events": [e.to_dict() for e in self.events],
            "extinct_lineages": [r.to_dict() for r in self.extinct_lineages],
            "state_trackers": {
                "last_stellar_era": str(self.last_stellar_era),
                "last_stellar_segment": int(self.last_stellar_segment),
                "prev_role_counts": {k: int(v) for k, v in self.prev_role_counts.items()},
                "peak_population_seen": int(self.peak_population_seen),
                "peak_population_tick": int(self.peak_population_tick),
                "last_peak_event_pop": int(self.last_peak_event_pop),
                "last_peak_event_tick": int(self.last_peak_event_tick),
                "wave_peak_pop": int(self.wave_peak_pop),
                "wave_peak_tick": int(self.wave_peak_tick),
                "in_collapse_wave": bool(self.in_collapse_wave),
                "morph_baseline": dict(self.morph_baseline) if self.morph_baseline is not None else None,
                "comm_baseline": dict(self.comm_baseline) if self.comm_baseline is not None else None,
                "migrated_empty": bool(self.migrated_empty),
                "peak_population_known": bool(self.peak_population_known),
                "baseline_tick": int(self.baseline_tick) if self.baseline_tick is not None else None,
            },
        }

    @classmethod
    def from_dict(cls, raw: Any, *, max_tick: int) -> "WorldHistoryArchive":
        if not isinstance(raw, dict):
            raise ValueError("lost_ages archive must be a JSON object")
        max_ev = _req_int(raw.get("max_events", 800), "lost_ages.max_events", min_val=50, max_val=5000)
        max_lin = _req_int(raw.get("max_extinct_lineages", 300), "lost_ages.max_extinct_lineages", min_val=20, max_val=2000)
        next_eid = _req_int(raw.get("next_event_id", 1), "lost_ages.next_event_id", min_val=1)

        raw_events = raw.get("events", [])
        if not isinstance(raw_events, list) or len(raw_events) > max_ev:
            raise ValueError("lost_ages.events must be a list within max_events")
        events: list[WorldHistoryEvent] = []
        seen_eids: set[int] = set()
        prev_eid = 0
        prev_tick = 0
        for idx, item in enumerate(raw_events):
            ev = WorldHistoryEvent.from_dict(item, max_tick=max_tick)
            if ev.event_id in seen_eids or ev.event_id >= next_eid or ev.event_id <= prev_eid:
                raise ValueError(f"lost_ages.events[{idx}] duplicate or non-monotonic event_id {ev.event_id}")
            if ev.tick < prev_tick:
                raise ValueError(f"lost_ages.events[{idx}] non-monotonic tick {ev.tick} < {prev_tick}")
            prev_eid = ev.event_id
            prev_tick = ev.tick
            seen_eids.add(ev.event_id)
            events.append(ev)

        raw_ext = raw.get("extinct_lineages", [])
        if not isinstance(raw_ext, list) or len(raw_ext) > max_lin:
            raise ValueError("lost_ages.extinct_lineages must be a list within max_extinct_lineages")
        extinct: list[ExtinctLineageRecord] = []
        seen_lids: set[int] = set()
        for idx, item in enumerate(raw_ext):
            rec = ExtinctLineageRecord.from_dict(item, max_tick=max_tick)
            if rec.lineage_id in seen_lids:
                raise ValueError(f"lost_ages.extinct_lineages[{idx}] duplicate lineage_id {rec.lineage_id}")
            seen_lids.add(rec.lineage_id)
            extinct.append(rec)

        trk = raw.get("state_trackers")
        if not isinstance(trk, dict):
            raise ValueError("lost_ages.state_trackers must be a JSON object")
        role_raw = trk.get("prev_role_counts")
        if not isinstance(role_raw, dict) or set(role_raw.keys()) != _VALID_ROLES:
            raise ValueError("lost_ages.state_trackers.prev_role_counts must have exact herbivore/omnivore/carnivore keys")
        prev_roles = {
            rk: _req_int(role_raw[rk], f"prev_role_counts.{rk}", min_val=0)
            for rk in ("herbivore", "omnivore", "carnivore")
        }
        in_col = trk.get("in_collapse_wave", False)
        if not isinstance(in_col, bool):
            raise ValueError("lost_ages.state_trackers.in_collapse_wave must be boolean")
        mig_empty = trk.get("migrated_empty", False)
        if not isinstance(mig_empty, bool):
            raise ValueError("lost_ages.state_trackers.migrated_empty must be boolean")
        peak_known = trk.get("peak_population_known", not mig_empty)
        if not isinstance(peak_known, bool):
            raise ValueError("lost_ages.state_trackers.peak_population_known must be boolean")
        raw_bt = trk.get("baseline_tick")
        baseline_tick = (
            _req_int(raw_bt, "lost_ages.state_trackers.baseline_tick", min_val=0, max_val=max_tick)
            if raw_bt is not None
            else None
        )
        last_era = str(trk.get("last_stellar_era", "disabled"))
        if last_era not in _VALID_STELLAR_ERAS:
            raise ValueError(f"lost_ages.state_trackers.last_stellar_era invalid '{last_era}'")

        def _check_morph_baseline() -> dict[str, float] | None:
            b = trk.get("morph_baseline")
            if b is None:
                return None
            if not isinstance(b, dict) or set(b.keys()) != _MORPH_KEYS:
                raise ValueError("lost_ages.state_trackers.morph_baseline must contain exact morphology keys")
            return {k: _req_float(b[k], f"morph_baseline.{k}", min_val=0.0, max_val=1.0) for k in ("ocular_crest", "chitin_shell", "thermal_mantle")}

        def _check_comm_baseline() -> dict[str, float] | None:
            b = trk.get("comm_baseline")
            if b is None:
                return None
            if not isinstance(b, dict) or set(b.keys()) != _COMM_MEAN_KEYS:
                raise ValueError("lost_ages.state_trackers.comm_baseline must contain exact communication keys")
            out = {k: _req_float(b[k], f"comm_baseline.{k}", min_val=0.0, max_val=1.0) for k in ("emission_gain", "receiver_gain", "range_investment")}
            out["signals_per_tick"] = _req_float(b["signals_per_tick"], "comm_baseline.signals_per_tick", min_val=0.0, max_val=1e6)
            return out

        peak_seen = _req_int(trk.get("peak_population_seen", 0), "peak_population_seen", min_val=0)
        peak_tick = _req_int(trk.get("peak_population_tick", 0), "peak_population_tick", min_val=0, max_val=max_tick)
        last_peak_pop = _req_int(trk.get("last_peak_event_pop", 0), "last_peak_event_pop", min_val=0)
        last_peak_tick = _req_int(trk.get("last_peak_event_tick", 0), "last_peak_event_tick", min_val=0, max_val=max_tick)
        wave_pop = _req_int(trk.get("wave_peak_pop", 0), "wave_peak_pop", min_val=0)
        wave_tick = _req_int(trk.get("wave_peak_tick", 0), "wave_peak_tick", min_val=0, max_val=max_tick)

        if last_peak_pop > peak_seen:
            raise ValueError(f"lost_ages last_peak_event_pop ({last_peak_pop}) > peak_population_seen ({peak_seen})")
        if wave_pop > peak_seen:
            raise ValueError(f"lost_ages wave_peak_pop ({wave_pop}) > peak_population_seen ({peak_seen})")
        if sum(prev_roles.values()) > peak_seen:
            raise ValueError(f"lost_ages prev_role_counts sum ({sum(prev_roles.values())}) > peak_population_seen ({peak_seen})")

        obj = cls(
            max_events=max_ev,
            max_extinct_lineages=max_lin,
            next_event_id=next_eid,
            events=events,
            extinct_lineages=extinct,
            _extinct_lineage_ids=seen_lids,
            last_stellar_era=last_era,
            last_stellar_segment=_req_int(trk.get("last_stellar_segment", -1), "last_stellar_segment", min_val=-1),
            prev_role_counts=prev_roles,
            peak_population_seen=peak_seen,
            peak_population_tick=peak_tick,
            last_peak_event_pop=last_peak_pop,
            last_peak_event_tick=last_peak_tick,
            wave_peak_pop=wave_pop,
            wave_peak_tick=wave_tick,
            in_collapse_wave=in_col,
            morph_baseline=_check_morph_baseline(),
            comm_baseline=_check_comm_baseline(),
            migrated_empty=mig_empty,
            peak_population_known=peak_known,
            baseline_tick=baseline_tick,
        )
        return obj
