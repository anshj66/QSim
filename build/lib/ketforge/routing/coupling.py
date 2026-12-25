"""Device connectivity as an undirected graph."""

from __future__ import annotations

from collections import deque

import numpy as np

from ..errors import ValidationError


class CouplingMap:
    """Which pairs of physical qubits can interact."""

    def __init__(self, num_qubits: int, edges):
        self.num_qubits = int(num_qubits)
        self.edges = sorted({tuple(sorted((int(a), int(b)))) for a, b in edges})
        if any(a == b or not 0 <= a < num_qubits or not 0 <= b < num_qubits for a, b in self.edges):
            raise ValidationError("an edge joins invalid qubits")
        self.neighbours = [[] for _ in range(self.num_qubits)]
        for a, b in self.edges:
            self.neighbours[a].append(b)
            self.neighbours[b].append(a)
        self.distance = np.full((num_qubits, num_qubits), -1, dtype=np.int64)
        for s in range(num_qubits):
            self.distance[s, s] = 0
            queue = deque([s])
            while queue:
                u = queue.popleft()
                for v in self.neighbours[u]:
                    if self.distance[s, v] < 0:
                        self.distance[s, v] = self.distance[s, u] + 1
                        queue.append(v)
        if np.any(self.distance < 0):
            raise ValidationError("the coupling map is not connected")

    def connected(self, a: int, b: int) -> bool:
        return self.distance[a, b] == 1

    def shortest_path(self, a: int, b: int) -> list[int]:
        path = [a]
        while path[-1] != b:
            path.append(min((v for v in self.neighbours[path[-1]]), key=lambda v: (self.distance[v, b], v)))
        return path

    @classmethod
    def line(cls, n: int):
        return cls(n, [(i, i + 1) for i in range(n - 1)])

    @classmethod
    def ring(cls, n: int):
        return cls(n, [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)])

    @classmethod
    def grid(cls, rows: int, columns: int):
        edges = [(r * columns + c, r * columns + c + 1) for r in range(rows) for c in range(columns - 1)]
        edges += [(r * columns + c, (r + 1) * columns + c) for r in range(rows - 1) for c in range(columns)]
        return cls(rows * columns, edges)

    @classmethod
    def star(cls, n: int):
        return cls(n, [(0, i) for i in range(1, n)])

    @classmethod
    def full(cls, n: int):
        return cls(n, [(i, j) for i in range(n) for j in range(i + 1, n)])

    def __repr__(self):
        return f"CouplingMap({self.num_qubits} qubits, {len(self.edges)} edges)"
