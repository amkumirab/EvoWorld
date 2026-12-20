"""Lineage tracking, interactive ancestry family tree builder, and genetic clustering."""

from __future__ import annotations

from typing import Any
import numpy as np

from ..engine.world import World


CLUSTER_NOTE = (
    "Genetic clusters are computed dynamically via greedy centroid grouping over normalized "
    "genotype vectors (threshold-based Euclidean distance). They represent phenotypic/genotypic "
    "similarity groups within this simulation, NOT biological species."
)


def summarize_lineages(world: World, limit: int = 40) -> dict[str, Any]:
    """Return active, dominant, and extinct founder lineage summaries."""
    all_lineages = [lin.to_dict() for lin in world.lineages.values()]
    active = [l for l in all_lineages if l["living_count"] > 0]
    extinct = [l for l in all_lineages if l["living_count"] == 0]

    active.sort(key=lambda l: (l["living_count"], l["total_members"]), reverse=True)
    extinct.sort(key=lambda l: (l["total_members"], l["max_generation"]), reverse=True)

    return {
        "total_lineages": len(all_lineages),
        "active_count": len(active),
        "extinct_count": len(extinct),
        "dominant": active[:limit],
        "extinct": extinct[:limit],
    }


def compute_genetic_clusters(world: World) -> dict[str, Any]:
    """Group living organisms into greedy Euclidean genotype clusters with documented limitations."""
    orgs = world.organisms
    if not orgs:
        return {"note": CLUSTER_NOTE, "cluster_count": 0, "clusters": []}

    thresh = world.config.analytics.species_cluster_threshold
    centroids: list[np.ndarray] = []
    clusters: list[dict[str, Any]] = []

    for org in orgs:
        vec = org.genome.normalized_array()
        best_idx = -1
        best_dist = float("inf")
        for idx, c in enumerate(centroids):
            dist = float(np.linalg.norm(vec - c) / np.sqrt(len(vec)))
            if dist <= thresh and dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx == -1:
            centroids.append(vec.copy())
            clusters.append(
                {
                    "cluster_id": len(clusters) + 1,
                    "count": 1,
                    "roles": {org.phenotype.role: 1},
                    "representative_id": org.id,
                    "avg_speed": org.genome.movement_speed,
                    "avg_body_size": org.genome.body_size,
                    "avg_food_preference": org.genome.food_preference,
                }
            )
        else:
            cl = clusters[best_idx]
            n = cl["count"]
            centroids[best_idx] = (centroids[best_idx] * n + vec) / (n + 1)
            cl["count"] = n + 1
            r = org.phenotype.role
            cl["roles"][r] = cl["roles"].get(r, 0) + 1
            cl["avg_speed"] = (cl["avg_speed"] * n + org.genome.movement_speed) / (n + 1)
            cl["avg_body_size"] = (cl["avg_body_size"] * n + org.genome.body_size) / (n + 1)
            cl["avg_food_preference"] = (cl["avg_food_preference"] * n + org.genome.food_preference) / (n + 1)

    for cl in clusters:
        cl["avg_speed"] = round(cl["avg_speed"], 3)
        cl["avg_body_size"] = round(cl["avg_body_size"], 3)
        cl["avg_food_preference"] = round(cl["avg_food_preference"], 3)

    clusters.sort(key=lambda c: c["count"], reverse=True)
    return {
        "note": CLUSTER_NOTE,
        "threshold": thresh,
        "cluster_count": len(clusters),
        "clusters": clusters[:25],
    }


def build_ancestry_tree(
    world: World,
    focus_org_id: int | None = None,
    lineage_id: int | None = None,
    max_nodes: int = 80,
) -> dict[str, Any]:
    """Build a bounded parent-child ancestry graph for an organism or lineage."""
    pool: dict[int, Any] = dict(world.org_by_id)
    for d in world.dead_records:
        pool.setdefault(d.id, d)
    for o in world.organisms:
        pool[o.id] = o

    if not pool:
        return {"nodes": [], "edges": [], "focus_id": focus_org_id}

    # Build child adjacency index
    children_map: dict[int, list[int]] = {}
    for oid, org in pool.items():
        for pid in org.parent_ids:
            children_map.setdefault(pid, []).append(oid)

    selected_ids: set[int] = set()

    if focus_org_id is not None and focus_org_id in pool:
        # Walk upward (ancestors) and downward (descendants) from focus_org_id
        up_queue = [focus_org_id]
        while up_queue and len(selected_ids) < max_nodes // 2:
            cur = up_queue.pop(0)
            if cur in selected_ids or cur not in pool:
                continue
            selected_ids.add(cur)
            for pid in pool[cur].parent_ids:
                if pid in pool and pid not in selected_ids:
                    up_queue.append(pid)

        down_queue = [focus_org_id]
        while down_queue and len(selected_ids) < max_nodes:
            cur = down_queue.pop(0)
            selected_ids.add(cur)
            for cid in children_map.get(cur, []):
                if cid in pool and cid not in selected_ids:
                    down_queue.append(cid)
    else:
        # Pick requested lineage or dominant active lineage
        target_lineage = lineage_id
        if target_lineage is None:
            sorted_lin = sorted(
                world.lineages.values(),
                key=lambda l: (l.living_count, l.total_members),
                reverse=True,
            )
            if sorted_lin:
                target_lineage = sorted_lin[0].lineage_id

        candidates = [
            org for org in pool.values()
            if target_lineage is None or org.lineage_id == target_lineage
        ]
        candidates.sort(key=lambda o: (o.generation, o.id))
        for org in candidates[:max_nodes]:
            selected_ids.add(org.id)

    nodes = []
    edges = []
    for oid in sorted(selected_ids):
        org = pool[oid]
        nodes.append(
            {
                "id": org.id,
                "generation": org.generation,
                "role": org.phenotype.role,
                "alive": org.alive,
                "lineage_id": org.lineage_id,
                "offspring_count": org.offspring_count,
                "age": org.age,
                "cause_of_death": org.cause_of_death,
                "mutations": org.mutations_from_parent,
                "speed": round(org.genome.movement_speed, 2),
                "body_size": round(org.genome.body_size, 2),
                "is_focus": org.id == focus_org_id,
            }
        )
        for pid in org.parent_ids:
            if pid in selected_ids:
                edges.append({"source": pid, "target": org.id})

    return {
        "focus_id": focus_org_id,
        "lineage_id": lineage_id,
        "nodes": nodes,
        "edges": edges,
    }
