"""Dynamic graph abstraction over discovered dependencies and causal structure."""

from __future__ import annotations

import networkx as nx

from aether.core.types import CausalGraph, SystemGraph


class DynamicGraphEngine:
    """Provides topological queries over SystemGraph and CausalGraph."""

    def __init__(self, graph: nx.DiGraph) -> None:
        self.graph = graph

    @classmethod
    def from_causal_graph(cls, causal_graph: CausalGraph) -> "DynamicGraphEngine":
        g = nx.DiGraph()
        for node in causal_graph.nodes:
            g.add_node(node)
        for edge in causal_graph.edges:
            if g.has_edge(edge.source, edge.target):
                existing = g[edge.source][edge.target]
                if edge.confidence > existing.get("confidence", 0.0):
                    g[edge.source][edge.target].update(
                        lag=edge.lag,
                        confidence=edge.confidence,
                        partial_corr=edge.partial_corr,
                    )
            else:
                g.add_edge(
                    edge.source,
                    edge.target,
                    lag=edge.lag,
                    confidence=edge.confidence,
                    partial_corr=edge.partial_corr,
                )
        return cls(g)

    @classmethod
    def from_system_graph(cls, sys_graph: SystemGraph) -> "DynamicGraphEngine":
        g = nx.DiGraph()
        for node in sys_graph.variables:
            g.add_node(node)
        for edge in sys_graph.edges:
            g.add_edge(
                edge.source,
                edge.target,
                lag=edge.best_lag,
                strength=edge.strength,
            )
        return cls(g)

    def parents(self, node: str) -> list[str]:
        return sorted(self.graph.predecessors(node)) if node in self.graph else []

    def children(self, node: str) -> list[str]:
        return sorted(self.graph.successors(node)) if node in self.graph else []

    def ancestors(self, node: str) -> list[str]:
        return sorted(nx.ancestors(self.graph, node)) if node in self.graph else []

    def descendants(self, node: str) -> list[str]:
        return sorted(nx.descendants(self.graph, node)) if node in self.graph else []

    def markov_blanket(self, node: str) -> list[str]:
        if node not in self.graph:
            return []
        mb = set(self.parents(node)) | set(self.children(node))
        for child in self.children(node):
            mb.update(self.parents(child))
        mb.discard(node)
        return sorted(mb)

    def feedback_cycles(self) -> list[list[str]]:
        return [sorted(c) for c in nx.simple_cycles(self.graph) if len(c) >= 2]
