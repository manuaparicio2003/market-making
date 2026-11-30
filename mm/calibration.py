"""Calibración del modelo con datos reales de cripto (Binance BTC/USDT vía ccxt).

Qué estimamos:
    sigma: volatilidad del mid en USD por raíz de segundo, a partir de cambios de
           precio de 1 segundo.
    A, k : la curva de "ejecución vs. distancia" lambda(delta) = A e^{-k delta}.
           Para cada trade medimos qué tan lejos llegó del mid vigente (aproximado
           por el último precio del segundo anterior). lambda(delta) es la cantidad
           de trades por segundo que llegaron al menos a distancia delta: eso es
           la tasa a la que se ejecutaría una orden límite parada ahí.
           Ajustamos log lambda = log A - k delta por mínimos cuadrados.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _exchange():
    import ccxt
    ex = ccxt.binance({"enableRateLimit": True, "options": {"fetchMarkets": ["spot"]}})
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if proxy:  # ccxt no toma el proxy del entorno por su cuenta
        ex.https_proxy = proxy
    return ex


def fetch_trades(symbol: str = "BTC/USDT", minutes: int = 30) -> pd.DataFrame:
    """Baja los trades públicos de los últimos `minutes` minutos."""
    ex = _exchange()
    since = ex.milliseconds() - minutes * 60_000
    rows, end = [], ex.milliseconds()
    while since < end:
        batch = ex.fetch_trades(symbol, since=since, limit=1000)
        if not batch:
            break
        rows.extend(batch)
        last = batch[-1]["timestamp"]
        if last <= since:
            break
        since = last + 1
    df = pd.DataFrame([{"ts": r["timestamp"], "price": r["price"], "amount": r["amount"],
                        "side": r["side"]} for r in rows]).drop_duplicates()
    df["time"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.sort_values("ts").reset_index(drop=True)


def fetch_book(symbol: str = "BTC/USDT", depth: int = 20) -> dict:
    ob = _exchange().fetch_order_book(symbol, limit=depth)
    bid, ask = ob["bids"][0][0], ob["asks"][0][0]
    return {"bid": bid, "ask": ask, "mid": (bid + ask) / 2, "spread": ask - bid,
            "bids": ob["bids"], "asks": ob["asks"]}


def mid_series(trades: pd.DataFrame, freq: str = "1s") -> pd.Series:
    """Precio de referencia por segundo (último trade), con relleno hacia adelante."""
    s = trades.set_index("time")["price"].resample(freq).last().ffill()
    return s


def estimate_sigma(mid: pd.Series, dt_seconds: float = 1.0) -> float:
    """Volatilidad aritmética: desvío de los cambios de precio / raíz de dt (USD/√s)."""
    d = mid.diff().dropna().to_numpy()
    return float(d.std(ddof=1) / np.sqrt(dt_seconds))


def intensity_curve(trades: pd.DataFrame, deltas: np.ndarray | None = None) -> pd.DataFrame:
    """Tasa empírica lambda(delta): trades por segundo que llegan a >= delta del mid."""
    mid = mid_series(trades)
    ref = mid.shift(1)  # mid vigente = último precio del segundo anterior
    sec = trades["time"].dt.floor("1s")
    ref_at_trade = ref.reindex(sec).to_numpy()
    dist = np.abs(trades["price"].to_numpy() - ref_at_trade)
    dist = dist[~np.isnan(dist)]
    duration = (trades["ts"].iloc[-1] - trades["ts"].iloc[0]) / 1000.0
    if deltas is None:
        hi = np.quantile(dist, 0.995)
        deltas = np.linspace(0, hi, 30)
    lam = np.array([(dist >= d).sum() / duration for d in deltas])
    return pd.DataFrame({"delta": deltas, "lambda": lam})


def fit_intensity(curve: pd.DataFrame) -> tuple[float, float]:
    """Ajusta log lambda = log A - k delta. Devuelve (A, k)."""
    c = curve[curve["lambda"] > 0]
    slope, intercept = np.polyfit(c["delta"], np.log(c["lambda"]), 1)
    return float(np.exp(intercept)), float(-slope)


def calibrate(trades: pd.DataFrame) -> dict:
    mid = mid_series(trades)
    sigma = estimate_sigma(mid)
    curve = intensity_curve(trades)
    A, k = fit_intensity(curve)
    duration = (trades["ts"].iloc[-1] - trades["ts"].iloc[0]) / 1000.0
    return {"sigma": sigma, "A": A, "k": k, "s0": float(mid.iloc[-1]),
            "n_trades": len(trades), "seconds": duration, "curve": curve, "mid": mid}


def load_or_fetch(symbol: str = "BTC/USDT", minutes: int = 30, refresh: bool = False) -> pd.DataFrame:
    """Usa el CSV guardado si existe (reproducible); si no, baja datos nuevos."""
    path = DATA_DIR / f"{symbol.replace('/', '')}_trades.csv"
    if path.exists() and not refresh:
        df = pd.read_csv(path)
        df["time"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        return df
    df = fetch_trades(symbol, minutes)
    DATA_DIR.mkdir(exist_ok=True)
    df.drop(columns="time").to_csv(path, index=False)
    return df


if __name__ == "__main__":
    t0 = time.time()
    tr = load_or_fetch(refresh=True)
    cal = calibrate(tr)
    print({k: v for k, v in cal.items() if k not in ("curve", "mid")})
    print(cal["curve"].head(10))
    print(fetch_book())
    print(f"{time.time() - t0:.1f}s")
