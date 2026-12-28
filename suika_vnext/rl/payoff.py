"""联赛和离线注册共用的精确对称 Nash 与实测矩阵，不加载训练器。"""
from __future__ import annotations
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def pfsp_probs(
    win_rates: Sequence[float],
    *,
    weighting: str = "squared",
) -> np.ndarray:
    """
    Prioritized Fictitious Self-Play opponent distribution (Vinyals et al., *Nature* 2019):
      - `'squared'` (`hard`):          `f(p) = (1 - p)^2`
      - `'variance'`:                  `f(p) = p * (1 - p)`
      - `'linear_capped'` (`exploiter`): `f(p) = max(0, 1 - min(p, 0.85))`
    """
    p = np.clip(np.asarray(win_rates, dtype=np.float64), 0.0, 1.0)
    if p.size == 0:
        return np.zeros((0,), dtype=np.float64)
    if weighting == "squared":
        w = np.square(1.0 - p)
    elif weighting == "variance":
        w = p * (1.0 - p)
    elif weighting == "linear_capped":
        w = np.maximum(0.0, 1.0 - np.minimum(p, 0.85))
    else:
        raise ValueError(f"Unknown PFSP weighting {weighting!r}")

    w = w + 1e-4
    tot = float(w.sum())
    if tot <= 0.0 or not np.isfinite(tot):
        return np.full_like(p, 1.0 / p.size)
    return w / tot


def solve_symmetric_nash(
    win_rate_matrix: np.ndarray,
    *,
    max_pivots: int = 4096,
    tol: float = 1e-11,
) -> Tuple[np.ndarray, float]:
    """
    Exact Two-Player Symmetric Zero-Sum Nash Equilibrium via Single-Phase Bland's-Rule Simplex LP.

    Given `M` (`[N, N]` with `M[i, j] + M[j, i] == 1.0`, `M[i, i] == 0.5`), `U = M - 0.5` is skew-symmetric
    (`U.T == -U`, game value `0.0`), and `B = M + 0.5 in [0.5, 1.5]` is strictly positive with game value `1.0`.
    Solves:
        `max  1^T x   s.t.   B x + s = 1,  x >= 0,  s >= 0`
    starting directly from the trivial BFS `(x = 0, s = 1)` (0 artificial variables, guaranteed bounded
    `1^T x <= 2.0`, cycle-free via Bland's smallest-subscript rule), returning `(p_star [N], min_expected_wr)`.
    """
    M = np.asarray(win_rate_matrix, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] == 0:
        raise ValueError(f"Expected non-empty square win_rate_matrix, got shape={M.shape}")
    N = M.shape[0]
    if N == 1:
        return np.array([1.0], dtype=np.float64), 0.5

    # Symmetrize numerically in case caller rounded floats
    U = 0.5 * ((M - 0.5) - (M - 0.5).T)
    M_sym = U + 0.5
    B = M_sym + 0.5  # strictly in [0.5, 1.5]

    # Simplex tableau for `max sum(x_j)` s.t. `B x + s = 1`
    # Variables `0 .. N-1` are `x`; `N .. 2N-1` are slacks `s`.
    # Tableau shape `[N + 1, 2N + 1]`:
    #   rows `0 .. N-1`: constraints `[A | I | rhs]`
    #   row  `N`:        reduced-cost row `[-c | 0 | obj]` (optimal when all entries in cols `0..2N-1` >= -tol)
    tab = np.zeros((N + 1, 2 * N + 1), dtype=np.float64)
    tab[:N, :N] = B
    tab[:N, N : 2 * N] = np.eye(N, dtype=np.float64)
    tab[:N, 2 * N] = 1.0
    tab[N, :N] = -1.0

    basis = list(range(N, 2 * N))

    for _ in range(int(max_pivots)):
        rc = tab[N, : 2 * N]
        entering_candidates = np.nonzero(rc < -tol)[0]
        if entering_candidates.size == 0:
            break
        col = int(entering_candidates[0])  # Bland's rule: smallest variable index

        col_vals = tab[:N, col]
        rhs = tab[:N, 2 * N]
        best_row = -1
        best_ratio = float("inf")
        best_basis_var = 10**9
        for r in range(N):
            a_rc = float(col_vals[r])
            if a_rc > tol:
                ratio = max(0.0, float(rhs[r])) / a_rc
                b_var = basis[r]
                if (ratio < best_ratio - tol) or (abs(ratio - best_ratio) <= tol and b_var < best_basis_var):
                    best_ratio = ratio
                    best_row = r
                    best_basis_var = b_var
        if best_row < 0:
            break

        piv = float(tab[best_row, col])
        tab[best_row, :] /= piv
        for r in range(N + 1):
            if r != best_row:
                factor = float(tab[r, col])
                if abs(factor) > 0.0:
                    tab[r, :] -= factor * tab[best_row, :]
        basis[best_row] = col

    x = np.zeros((N,), dtype=np.float64)
    for r, b_var in enumerate(basis):
        if b_var < N:
            x[b_var] = max(0.0, float(tab[r, 2 * N]))
    tot = float(x.sum())
    if tot <= tol or not np.isfinite(tot):
        p_star = np.full((N,), 1.0 / N, dtype=np.float64)
    else:
        p_star = x / tot
    min_wr = float((p_star @ M_sym).min())
    return p_star, min_wr


class SymmetricPayoffMatrix:
    """Anti-symmetric decayed empirical BO3 payoff tracker over league agents."""

    def __init__(self, agents: Sequence[str] = (), *, decay: float = 0.99) -> None:
        self.decay = float(decay)
        self.agents: List[str] = []
        self.wins = np.zeros((0, 0), dtype=np.float64)
        self.games = np.zeros((0, 0), dtype=np.float64)
        for aid in agents:
            self.ensure_agent(aid)

    def ensure_agent(self, agent_id: str) -> int:
        aid = str(agent_id)
        if aid in self.agents:
            return self.agents.index(aid)
        n = len(self.agents)
        self.agents.append(aid)
        w2 = np.zeros((n + 1, n + 1), dtype=np.float64)
        g2 = np.zeros((n + 1, n + 1), dtype=np.float64)
        if n > 0:
            w2[:n, :n] = self.wins
            g2[:n, :n] = self.games
        self.wins = w2
        self.games = g2
        return n

    def record_matches(self, id_a: str, id_b: str, *, wins_a: int, losses_a: int) -> None:
        if id_a == id_b or (wins_a <= 0 and losses_a <= 0):
            return
        i = self.ensure_agent(id_a)
        j = self.ensure_agent(id_b)
        n_m = int(wins_a) + int(losses_a)
        d = self.decay ** n_m
        self.wins[i, j] = self.wins[i, j] * d + float(wins_a)
        self.wins[j, i] = self.wins[j, i] * d + float(losses_a)
        self.games[i, j] = self.games[i, j] * d + float(n_m)
        self.games[j, i] = self.games[j, i] * d + float(n_m)

    def win_rate(self, id_a: str, id_b: str, *, prior_strength: float = 1.0) -> float:
        if id_a == id_b:
            return 0.5
        if id_a not in self.agents or id_b not in self.agents:
            return 0.5
        i = self.agents.index(id_a)
        j = self.agents.index(id_b)
        p = 0.5 * float(prior_strength)
        return float((self.wins[i, j] + p) / (self.games[i, j] + float(prior_strength)))

    def win_rate_matrix(self, *, prior_strength: float = 1.0) -> np.ndarray:
        n = len(self.agents)
        if n == 0:
            return np.zeros((0, 0), dtype=np.float64)
        p = 0.5 * float(prior_strength)
        M = (self.wins + p) / (self.games + float(prior_strength))
        np.fill_diagonal(M, 0.5)
        return M

    def to_dict(self) -> Dict[str, Any]:
        M = self.win_rate_matrix()
        nash_p, min_wr = solve_symmetric_nash(M) if len(self.agents) > 0 else (np.zeros((0,)), 0.5)
        return {
            "decay": self.decay,
            "agents": list(self.agents),
            "wins": self.wins.tolist(),
            "games": self.games.tolist(),
            "win_rate_matrix": np.round(M, 4).tolist(),
            "nash_mixture": {aid: round(float(p), 5) for aid, p in zip(self.agents, nash_p)},
            "nash_min_expected_wr": round(min_wr, 5),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SymmetricPayoffMatrix":
        obj = cls(d.get("agents", ()), decay=float(d.get("decay", 0.99)))
        if obj.agents:
            obj.wins = np.asarray(d["wins"], dtype=np.float64)
            obj.games = np.asarray(d["games"], dtype=np.float64)
        return obj
