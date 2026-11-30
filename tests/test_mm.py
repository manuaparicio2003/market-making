import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mm import (MarketParams, as_quotes, compare, fill_intensity, max_drawdown,
                optimal_spread, reservation_price, run_strategy, simulate_mid)
from mm.calibration import estimate_sigma, fit_intensity, intensity_curve


# --- Fórmulas cerradas ---------------------------------------------------------

def test_reservation_price_valor_a_mano():
    # r = 100 - 3 * 0.1 * 2^2 * 0.5 = 99.4
    assert reservation_price(100, 3, 0.1, 2.0, 0.5) == pytest.approx(99.4)


def test_reservation_price_sin_inventario_es_el_mid():
    assert reservation_price(100, 0, 0.5, 2.0, 1.0) == 100


def test_reservation_price_baja_con_inventario_largo_y_sube_con_corto():
    assert reservation_price(100, 5, 0.1, 2, 1) < 100 < reservation_price(100, -5, 0.1, 2, 1)


def test_spread_valor_a_mano():
    # 0.1*4*1 + (2/0.1)*ln(1+0.1/1.5) = 0.4 + 20*ln(1.0666...) = 1.6908
    expected = 0.4 + 20 * np.log(1 + 0.1 / 1.5)
    assert optimal_spread(0.1, 2.0, 1.5, 1.0) == pytest.approx(expected)
    assert expected == pytest.approx(1.6908, abs=1e-4)


def test_spread_con_aversion_cero_tiende_a_2_sobre_k():
    assert optimal_spread(1e-9, 2.0, 1.5, 1.0) == pytest.approx(2 / 1.5, rel=1e-6)
    assert optimal_spread(0.0, 2.0, 1.5, 1.0) == pytest.approx(2 / 1.5)


def test_spread_crece_con_volatilidad_y_plazo():
    assert optimal_spread(0.1, 3, 1.5, 1) > optimal_spread(0.1, 2, 1.5, 1)
    assert optimal_spread(0.1, 2, 1.5, 1) > optimal_spread(0.1, 2, 1.5, 0.1)


def test_quotes_centradas_en_reserva_y_ancho_correcto():
    b, a = as_quotes(100, 2, 0.1, 2.0, 1.5, 0.5)
    r = reservation_price(100, 2, 0.1, 2.0, 0.5)
    assert (a + b) / 2 == pytest.approx(r)
    assert a - b == pytest.approx(optimal_spread(0.1, 2.0, 1.5, 0.5))


def test_intensidad_exponencial():
    assert fill_intensity(0, 140, 1.5) == pytest.approx(140)
    assert fill_intensity(1, 140, 1.5) == pytest.approx(140 * np.exp(-1.5))


# --- Simulador -----------------------------------------------------------------

def test_mid_tiene_la_volatilidad_pedida():
    mp = MarketParams(sigma=2.0, dt=0.01, T=1.0)
    mid = simulate_mid(mp, 4000, np.random.default_rng(0))
    sd = np.diff(mid, axis=1).std() / np.sqrt(mp.dt)
    assert sd == pytest.approx(2.0, rel=0.02)


def test_frecuencia_de_ejecuciones_coincide_con_poisson():
    # Mid fijo y spread fijo: la tasa de fills por lado debe ser A e^{-k delta}.
    mp = MarketParams(T=1.0, dt=0.001, A=140, k=1.5, sigma=0.0)
    rng = np.random.default_rng(1)
    n = 2000
    mid = np.full((n, mp.n_steps + 1), 100.0)
    u = (rng.random((n, mp.n_steps)), rng.random((n, mp.n_steps)))
    res = run_strategy(mp, "fixed", mid, u, fixed_spread=2.0)
    expected_per_side = 140 * np.exp(-1.5 * 1.0) * mp.T
    assert res.n_trades.mean() / 2 == pytest.approx(expected_per_side, rel=0.03)


def test_contabilidad_pnl_cash_mas_inventario_por_mid():
    a, f = compare(MarketParams(), gamma=0.1, n_paths=50, seed=3)
    for r in (a, f):
        np.testing.assert_allclose(r.pnl, r.cash + r.inventory * r.mid)


def test_sin_volatilidad_spread_fijo_gana_medio_spread_por_trade():
    mp = MarketParams(sigma=0.0)
    a, f = compare(mp, fixed_spread=1.0, n_paths=200, seed=4)
    np.testing.assert_allclose(f.pnl[:, -1], 0.5 * f.n_trades)


def test_limite_de_inventario_se_respeta():
    a, f = compare(MarketParams(), gamma=0.01, n_paths=200, q_max=3)
    assert np.abs(a.inventory).max() <= 3
    assert np.abs(f.inventory).max() <= 3


def test_as_reduce_riesgo_de_inventario_vs_spread_fijo():
    # Resultado central del paper: A-S tiene menor dispersión de P&L e inventario.
    a, f = compare(MarketParams(), gamma=0.1, n_paths=1000, seed=42)
    assert a.pnl[:, -1].std() < 0.7 * f.pnl[:, -1].std()
    assert a.inventory[:, -1].std() < 0.5 * f.inventory[:, -1].std()


def test_replica_orden_de_magnitud_del_paper():
    # Avellaneda-Stoikov (2008), gamma=0.1: P&L ~62.9 (desvío 5.9), inventario final desvío ~2.8.
    a, _ = compare(MarketParams(), gamma=0.1, n_paths=1000, seed=42)
    assert 50 < a.pnl[:, -1].mean() < 70
    assert 4 < a.pnl[:, -1].std() < 9
    assert 2 < a.inventory[:, -1].std() < 4


def test_max_drawdown():
    assert max_drawdown(np.array([0, 5, 2, 8, 3, 4.0])) == pytest.approx(5)


# --- Calibración -----------------------------------------------------------------

def _fake_trades(sigma=2.0, A=8.0, k=0.5, seconds=3000, seed=0):
    """Genera trades sintéticos con una ley de distancias conocida para validar el ajuste."""
    rng = np.random.default_rng(seed)
    mid = 100 + np.cumsum(sigma * rng.standard_normal(seconds))
    rows = []
    for s in range(1, seconds):
        n = rng.poisson(A)
        dist = rng.exponential(1 / k, n)
        sign = rng.choice([-1, 1], n)
        ts = s * 1000 + np.sort(rng.integers(0, 999, n))
        rows += list(zip(ts, mid[s - 1] + sign * dist))
        rows.append((s * 1000 + 999, mid[s]))  # último trade del segundo = mid
    df = pd.DataFrame(rows, columns=["ts", "price"]).sort_values("ts")
    df["time"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df


def test_fit_intensity_recupera_parametros():
    deltas = np.linspace(0, 5, 20)
    curve = pd.DataFrame({"delta": deltas, "lambda": 12 * np.exp(-0.8 * deltas)})
    A, k = fit_intensity(curve)
    assert A == pytest.approx(12) and k == pytest.approx(0.8)


def test_calibracion_sobre_trades_sinteticos():
    tr = _fake_trades()
    curve = intensity_curve(tr, deltas=np.linspace(0.5, 6, 15))
    A, k = fit_intensity(curve)
    assert k == pytest.approx(0.5, rel=0.1)
    assert A == pytest.approx(8.0, rel=0.15)


def test_estimate_sigma():
    rng = np.random.default_rng(5)
    s = pd.Series(100 + np.cumsum(3.0 * rng.standard_normal(20000)))
    assert estimate_sigma(s) == pytest.approx(3.0, rel=0.02)
