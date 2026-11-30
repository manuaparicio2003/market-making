"""Métricas de desempeño para comparar estrategias de market making."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulator import SimResult


def max_drawdown(pnl_path: np.ndarray) -> np.ndarray:
    """Máxima caída desde el pico del P&L acumulado (en unidades de precio), por camino."""
    peak = np.maximum.accumulate(pnl_path, axis=-1)
    return np.max(peak - pnl_path, axis=-1)


def summarize(res: SimResult) -> dict:
    final = res.pnl[:, -1]
    q_final = res.inventory[:, -1]
    std = final.std(ddof=1) if final.size > 1 else np.nan
    return {
        "P&L medio": final.mean(),
        "Desvío P&L": std,
        "Sharpe (media/desvío)": final.mean() / std if std > 0 else np.nan,
        "Drawdown máx. medio": max_drawdown(res.pnl).mean(),
        "Inventario final medio": q_final.mean(),
        "Desvío inventario final": q_final.std(ddof=1) if q_final.size > 1 else np.nan,
        "|Inventario| máx. medio": np.abs(res.inventory).max(axis=1).mean(),
        "Operaciones por camino": res.n_trades.mean(),
    }


def comparison_table(res_as: SimResult, res_fx: SimResult) -> pd.DataFrame:
    return pd.DataFrame({
        "Avellaneda-Stoikov": summarize(res_as),
        "Spread fijo": summarize(res_fx),
    })
