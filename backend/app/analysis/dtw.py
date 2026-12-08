"""Constrained dynamic time warping (docs/ANALYSIS_METHODS.md §4).

* Band: |j - c(i)| <= W around the EXPECTED mapping c(i) (not the diagonal).
* Steps (i-1, j-1), (i-1, j-2), (i-2, j-1): local slope limited to [1/2, 2].
* Symmetric step weights (Manhattan length of the step: 2 or 3) so paths that skip cells are not
  favoured; a path's mean cost = accumulated / (2 + Δi + Δj).
* Open begin/end within ``open_frames`` of either sequence's start/end. Skipped frames are charged
  a typical cost (75th percentile) and paths are normalised over the FULL extent, so the path does
  not drop poorly matching frames at the ends merely to lower its average cost.
* Band-limited storage + per-row vectorization: O(n_ref * band) time and memory.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.core.errors import AppError

INF = np.float64(np.inf)


@dataclass
class DTWResult:
    i: np.ndarray  # ref indices along the path (strictly increasing)
    j: np.ndarray  # perf indices along the path (strictly increasing)
    local_cost: np.ndarray  # cost of each path cell
    mean_cost: float


def band_limits(center: np.ndarray, band: int, n_perf: int) -> tuple[np.ndarray, np.ndarray]:
    lo = np.clip(np.round(center).astype(int) - band, 0, n_perf - 1)
    hi = np.clip(np.round(center).astype(int) + band, 0, n_perf - 1)
    return lo, hi


def constrained_dtw(
    cost_rows: list[np.ndarray], lo: np.ndarray, n_perf: int, open_frames: int
) -> DTWResult:
    """cost_rows[i] holds costs for perf indices lo[i]..lo[i]+len-1 (finite)."""
    n_ref = len(cost_rows)
    all_costs = np.concatenate(cost_rows) if cost_rows else np.zeros(1)
    skip = float(np.percentile(all_costs, 75)) if len(all_costs) else 1.0
    D: list[np.ndarray] = []
    back: list[np.ndarray] = []  # 0 diag, 1 (1,2), 2 (2,1), 3 start
    si: list[np.ndarray] = []  # start ref index of the best path ending here
    sj: list[np.ndarray] = []

    def gather(row: int, js: np.ndarray, arrs: list[np.ndarray], fill: float) -> np.ndarray:
        if row < 0:
            return np.full(len(js), fill)
        idx = js - lo[row]
        ok = (idx >= 0) & (idx < len(arrs[row]))
        out = np.full(len(js), fill, dtype=np.float64)
        out[ok] = arrs[row][idx[ok]]
        return out

    for i in range(n_ref):
        C = cost_rows[i].astype(np.float64)
        js = lo[i] + np.arange(len(C))
        cand = np.stack(
            [
                gather(i - 1, js - 1, D, INF) + 2 * C,
                gather(i - 1, js - 2, D, INF) + 3 * C,
                gather(i - 2, js - 1, D, INF) + 3 * C,
                np.where((i <= open_frames) & (js <= open_frames), 2 * C + skip * (i + js), INF),
            ]
        )
        best = np.argmin(cand, axis=0)
        D.append(cand[best, np.arange(len(C))])
        back.append(best.astype(np.int8))
        prev_si = np.stack(
            [gather(i - 1, js - 1, si, -1), gather(i - 1, js - 2, si, -1), gather(i - 2, js - 1, si, -1), np.full(len(js), i)]
        )
        prev_sj = np.stack(
            [gather(i - 1, js - 1, sj, -1), gather(i - 1, js - 2, sj, -1), gather(i - 2, js - 1, sj, -1), js.astype(float)]
        )
        si.append(prev_si[best, np.arange(len(C))])
        sj.append(prev_sj[best, np.arange(len(C))])

    # Choose the end: last ref row near the perf end, or the perf end column near the ref end.
    best_val, best_end = INF, None
    for i in range(max(0, n_ref - 1 - open_frames), n_ref):
        js = lo[i] + np.arange(len(D[i]))
        for k in np.nonzero((js >= n_perf - 1 - open_frames) & ((i == n_ref - 1) | (js == n_perf - 1)))[0]:
            if not np.isfinite(D[i][k]):
                continue
            # Full-extent normalisation: unmatched tail frames are charged the skip cost too.
            v = (D[i][k] + skip * ((n_ref - 1 - i) + (n_perf - 1 - js[k]))) / (n_ref + n_perf)
            if v < best_val:
                best_val, best_end = v, (i, int(js[k]))
    if best_end is None:
        raise AppError(
            "The two performances could not be aligned (no valid path within the allowed time warp).",
            hint="Check that both trims cover the same part of the choreography, then try again.",
        )
    # Backtrack.
    path_i, path_j, costs = [], [], []
    i, j = best_end
    while True:
        k = j - lo[i]
        path_i.append(i)
        path_j.append(j)
        costs.append(float(cost_rows[i][k]))
        step = int(back[i][k])
        if step == 3:
            break
        di, dj = {0: (1, 1), 1: (1, 2), 2: (2, 1)}[step]
        i, j = i - di, j - dj
    return DTWResult(
        i=np.array(path_i[::-1]),
        j=np.array(path_j[::-1]),
        local_cost=np.array(costs[::-1]),
        mean_cost=float(best_val),
    )


def path_to_mapping(res: DTWResult, ref_grid: np.ndarray, perf_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per covered ref grid index: matched perf time (interpolated over skipped ref indices) and
    local cost. Returns (ref_idx, perf_times, cost)."""
    i0, i1 = int(res.i[0]), int(res.i[-1])
    ref_idx = np.arange(i0, i1 + 1)
    perf_idx = np.interp(ref_idx, res.i, res.j)
    cost = np.interp(ref_idx, res.i, res.local_cost)
    perf_times = np.interp(perf_idx, np.arange(len(perf_grid)), perf_grid)
    return ref_idx, perf_times, cost
