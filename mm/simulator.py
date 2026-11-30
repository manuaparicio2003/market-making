"""Simulador Monte Carlo de market making.

Mercado:
    - El mid sigue un browniano aritmético: ds = sigma dW (o se usa un camino real).
    - En cada paso dt, una orden nuestra a distancia delta del mid se ejecuta
      con probabilidad 1 - exp(-A e^{-k delta} dt) (llegada Poisson).

Estrategias:
    - "as":    Avellaneda-Stoikov (precio de reserva + spread óptimo).
    - "fixed": spread fijo simétrico alrededor del mid, sin mirar inventario.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import as_quotes, fill_intensity


@dataclass
class MarketParams:
    s0: float = 100.0
    T: float = 1.0
    dt: float = 0.005
    sigma: float = 2.0
    A: float = 140.0
    k: float = 1.5

    @property
    def n_steps(self) -> int:
        return int(round(self.T / self.dt))


@dataclass
class SimResult:
    """Caminos (n_paths x n_steps+1) de la simulación."""
    t: np.ndarray
    mid: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    inventory: np.ndarray
    cash: np.ndarray
    pnl: np.ndarray            # mark-to-market: cash + q * mid
    n_trades: np.ndarray       # ejecuciones totales por camino
    meta: dict = field(default_factory=dict)


def simulate_mid(mp: MarketParams, n_paths: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.standard_normal((n_paths, mp.n_steps))
    steps = mp.sigma * np.sqrt(mp.dt) * z
    mid = np.empty((n_paths, mp.n_steps + 1))
    mid[:, 0] = mp.s0
    mid[:, 1:] = mp.s0 + np.cumsum(steps, axis=1)
    return mid


def run_strategy(
    mp: MarketParams,
    strategy: str,
    mid: np.ndarray,
    uniforms: tuple[np.ndarray, np.ndarray],
    gamma: float = 0.1,
    fixed_spread: float | None = None,
    q_max: float | None = None,
    order_size: float = 1.0,
) -> SimResult:
    """Corre una estrategia sobre caminos de mid y sorteos dados (common random numbers).

    Usar los mismos `mid` y `uniforms` para dos estrategias hace la comparación justa:
    ambas enfrentan exactamente el mismo mercado y la misma "suerte" de llegadas.
    """
    n_paths, n1 = mid.shape
    n = n1 - 1
    u_bid, u_ask = uniforms
    t = np.arange(n1) * mp.dt

    q = np.zeros(n_paths)
    x = np.zeros(n_paths)
    inv = np.zeros((n_paths, n1))
    cash = np.zeros((n_paths, n1))
    bids = np.full((n_paths, n1), np.nan)
    asks = np.full((n_paths, n1), np.nan)
    trades = np.zeros(n_paths)

    for i in range(n):
        s = mid[:, i]
        tau = mp.T - t[i]
        if strategy == "as":
            b, a = as_quotes(s, q, gamma, mp.sigma, mp.k, tau)
        elif strategy == "fixed":
            half = fixed_spread / 2.0
            b, a = s - half, s + half
        else:
            raise ValueError(f"estrategia desconocida: {strategy}")

        db = s - b  # distancia del bid al mid
        da = a - s
        p_bid = 1.0 - np.exp(-fill_intensity(db, mp.A, mp.k) * mp.dt)
        p_ask = 1.0 - np.exp(-fill_intensity(da, mp.A, mp.k) * mp.dt)
        hit_bid = u_bid[:, i] < p_bid   # alguien nos vende: compramos al bid
        hit_ask = u_ask[:, i] < p_ask   # alguien nos compra: vendemos al ask
        if q_max is not None:
            hit_bid &= q < q_max
            hit_ask &= q > -q_max

        q = q + order_size * (hit_bid.astype(float) - hit_ask.astype(float))
        x = x - order_size * hit_bid * b + order_size * hit_ask * a
        trades += hit_bid.astype(float) + hit_ask.astype(float)

        bids[:, i], asks[:, i] = b, a
        inv[:, i + 1] = q
        cash[:, i + 1] = x

    pnl = cash + inv * mid
    return SimResult(t, mid, bids, asks, inv, cash, pnl, trades,
                     meta={"strategy": strategy, "gamma": gamma, "fixed_spread": fixed_spread})


def compare(
    mp: MarketParams,
    gamma: float = 0.1,
    fixed_spread: float | None = None,
    n_paths: int = 1000,
    seed: int = 42,
    q_max: float | None = None,
    mid: np.ndarray | None = None,
) -> tuple[SimResult, SimResult]:
    """Corre A-S y spread fijo sobre el mismo mercado.

    Si no se da `fixed_spread`, se usa el spread A-S promedio en el tiempo, para que
    ambas estrategias "cobren" lo mismo por operación y la diferencia sea sólo el
    manejo de inventario (igual que la estrategia simétrica del paper).
    `mid` permite pasar un camino de precios real (1 x n_steps+1), replicado por camino.
    """
    rng = np.random.default_rng(seed)
    if mid is None:
        mid = simulate_mid(mp, n_paths, rng)
    else:
        mid = np.broadcast_to(np.asarray(mid, float), (n_paths, mid.shape[-1])).copy()
    shape = (n_paths, mid.shape[1] - 1)
    uniforms = (rng.random(shape), rng.random(shape))

    if fixed_spread is None:
        from .model import optimal_spread
        taus = mp.T - np.arange(shape[1]) * mp.dt
        fixed_spread = float(np.mean(optimal_spread(gamma, mp.sigma, mp.k, taus)))

    res_as = run_strategy(mp, "as", mid, uniforms, gamma=gamma, q_max=q_max)
    res_fx = run_strategy(mp, "fixed", mid, uniforms, gamma=gamma,
                          fixed_spread=fixed_spread, q_max=q_max)
    return res_as, res_fx
