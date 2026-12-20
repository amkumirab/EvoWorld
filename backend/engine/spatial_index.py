"""Uniform-grid spatial hash for O(1)-average local neighborhood queries."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Generic, TypeVar, Protocol


class HasPosition(Protocol):
    x: float
    y: float


T = TypeVar("T", bound=HasPosition)


class SpatialHash(Generic[T]):
    """2D uniform grid spatial index avoiding O(N^2) all-to-all comparisons."""

    def __init__(self, cell_size: float = 60.0) -> None:
        if cell_size <= 0:
            raise ValueError("cell_size must be positive")
        self.cell_size = float(cell_size)
        self.inv_cell_size = 1.0 / self.cell_size
        self._cells: dict[tuple[int, int], list[T]] = defaultdict(list)
        self._cols: dict[int, dict[int, list[T]]] = {}

    def clear(self) -> None:
        """Remove all indexed items."""
        self._cells.clear()
        self._cols.clear()

    def _key(self, x: float, y: float) -> tuple[int, int]:
        return (int(math.floor(x * self.inv_cell_size)), int(math.floor(y * self.inv_cell_size)))

    def insert(self, item: T) -> None:
        """Insert a single positioned item into its grid cell."""
        cx = int(math.floor(item.x * self.inv_cell_size))
        cy = int(math.floor(item.y * self.inv_cell_size))
        col = self._cols.get(cx)
        if col is None:
            bucket = [item]
            self._cols[cx] = {cy: bucket}
            self._cells[(cx, cy)] = bucket
        else:
            bucket = col.get(cy)
            if bucket is None:
                bucket = [item]
                col[cy] = bucket
                self._cells[(cx, cy)] = bucket
            else:
                bucket.append(item)

    def rebuild(self, items: list[T]) -> None:
        """Clear and insert all items in bulk."""
        cells = self._cells
        cols = self._cols
        cells.clear()
        cols.clear()
        inv = self.inv_cell_size
        floor = math.floor
        for item in items:
            cx = int(floor(item.x * inv))
            cy = int(floor(item.y * inv))
            col = cols.get(cx)
            if col is None:
                bucket = [item]
                cols[cx] = {cy: bucket}
                cells[(cx, cy)] = bucket
            else:
                bucket = col.get(cy)
                if bucket is None:
                    bucket = [item]
                    col[cy] = bucket
                    cells[(cx, cy)] = bucket
                else:
                    bucket.append(item)

    def iter_buckets(self, x: float, y: float, radius: float) -> list[list[T]]:
        """Return candidate cell buckets overlapping the bounding box of (x, y, radius)."""
        if radius <= 0.0 or not self._cols:
            return []
        inv = self.inv_cell_size
        floor = math.floor
        min_cx = int(floor((x - radius) * inv))
        max_cx = int(floor((x + radius) * inv))
        min_cy = int(floor((y - radius) * inv))
        max_cy = int(floor((y + radius) * inv))
        cols_get = self._cols.get
        out: list[list[T]] = []
        app = out.append
        for cx in range(min_cx, max_cx + 1):
            col = cols_get(cx)
            if col is None:
                continue
            col_get = col.get
            for cy in range(min_cy, max_cy + 1):
                b = col_get(cy)
                if b is not None:
                    app(b)
        return out

    def query_radius(
        self,
        x: float,
        y: float,
        radius: float,
        exclude_item: T | None = None,
    ) -> list[tuple[T, float]]:
        """Return all items strictly within Euclidean radius, with squared distance."""
        if radius <= 0.0 or not self._cols:
            return []

        inv = self.inv_cell_size
        floor = math.floor
        min_cx = int(floor((x - radius) * inv))
        max_cx = int(floor((x + radius) * inv))
        min_cy = int(floor((y - radius) * inv))
        max_cy = int(floor((y + radius) * inv))

        r_sq = radius * radius
        results: list[tuple[T, float]] = []
        app = results.append
        cols_get = self._cols.get

        for cx in range(min_cx, max_cx + 1):
            col = cols_get(cx)
            if col is None:
                continue
            col_get = col.get
            for cy in range(min_cy, max_cy + 1):
                bucket = col_get(cy)
                if bucket is None:
                    continue
                for item in bucket:
                    if item is exclude_item:
                        continue
                    dx = item.x - x
                    dy = item.y - y
                    d_sq = dx * dx + dy * dy
                    if d_sq <= r_sq:
                        app((item, d_sq))
        return results
