"""Entity resolution via dynamical coupling affinity and lexical token alignment."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from aether.core.types import DependencyEdge, EntityCluster, SignalProfile


def _tokenize(name: str) -> set[str]:
    tokens = {t for t in re.split(r"[_\-.:\s]+", name.lower()) if len(t) >= 2}
    # Ignore pure measurement suffixes so coupling dominates over unit nouns
    stop = {"temp", "pressure", "flow", "speed", "current", "valve", "cmd", "outlet", "vibration"}
    meaningful = tokens - stop
    return meaningful if meaningful else tokens


def resolve_entities(
    variables: list[str],
    edges: list[DependencyEdge],
    profiles: list[SignalProfile],
    distance_threshold: float = 0.65,
) -> list[EntityCluster]:
    """Cluster observed signals into latent equipment/subsystem entities."""
    n = len(variables)
    if n == 0:
        return []
    if n == 1:
        return [
            EntityCluster(
                entity_id="entity_01",
                name="subsystem_01",
                variables=list(variables),
                cohesion_score=1.0,
            )
        ]

    idx_map = {v: i for i, v in enumerate(variables)}
    affinity = np.eye(n, dtype=float)

    for edge in edges:
        i = idx_map.get(edge.source)
        j = idx_map.get(edge.target)
        if i is None or j is None:
            continue
        # Penalize long delays slightly so tightly coupled local units group together
        lag_decay = 1.0 / (1.0 + 0.25 * max(0, edge.best_lag - 1))
        score = edge.strength * lag_decay
        affinity[i, j] = max(affinity[i, j], score)
        affinity[j, i] = max(affinity[j, i], score)

    tokens = [_tokenize(v) for v in variables]
    for i in range(n):
        for j in range(i + 1, n):
            inter = len(tokens[i] & tokens[j])
            union = len(tokens[i] | tokens[j])
            jaccard = inter / union if union > 0 else 0.0
            combined = float(np.clip(0.75 * affinity[i, j] + 0.25 * jaccard, 0.0, 1.0))
            affinity[i, j] = combined
            affinity[j, i] = combined

    dist = np.clip(1.0 - affinity, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    labels = fcluster(Z, t=distance_threshold, criterion="distance")

    groups: dict[int, list[str]] = defaultdict(list)
    for var, lbl in zip(variables, labels):
        groups[int(lbl)].append(var)

    clusters: list[EntityCluster] = []
    for k, (_, members) in enumerate(sorted(groups.items(), key=lambda kv: kv[1][0]), start=1):
        if len(members) == 1:
            cohesion = 1.0
        else:
            sub_idx = [idx_map[m] for m in members]
            pair_vals = [
                affinity[a, b]
                for idx_a, a in enumerate(sub_idx)
                for b in sub_idx[idx_a + 1 :]
            ]
            cohesion = float(np.mean(pair_vals)) if pair_vals else 1.0

        # Infer descriptive subsystem name from dominant shared prefix/token
        all_toks: list[str] = []
        for m in members:
            all_toks.extend(sorted(_tokenize(m)))
        dominant = max(set(all_toks), key=all_toks.count) if all_toks else f"unit_{k:02d}"
        clusters.append(
            EntityCluster(
                entity_id=f"entity_{k:02d}",
                name=f"{dominant}_subsystem",
                variables=sorted(members),
                cohesion_score=round(cohesion, 4),
                inferred_subsystem_type=dominant,
            )
        )
    return clusters
