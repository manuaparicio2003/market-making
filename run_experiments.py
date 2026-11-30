"""Genera los resultados del README: tablas en results/ y gráficos.

Correr con:  uv run python projects/market-making/run_experiments.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mm import MarketParams, comparison_table, compare  # noqa: E402
from mm.calibration import calibrate, load_or_fetch  # noqa: E402

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 200)

# 1) Parámetros del paper
mp = MarketParams()
res_as, res_fx = compare(mp, gamma=0.1, n_paths=1000, seed=42)
t1 = comparison_table(res_as, res_fx)
t1.round(2).to_csv(OUT / "paper_gamma0.1.csv")
print("Paper, gamma=0.1\n", t1.round(2))

# 2) Frontera: variar gamma
rows = []
for g in [0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]:
    a, f = compare(mp, gamma=g, n_paths=1000, seed=42)
    rows.append({"gamma": g, "AS media": a.pnl[:, -1].mean(), "AS desvío": a.pnl[:, -1].std(ddof=1),
                 "Fijo media": f.pnl[:, -1].mean(), "Fijo desvío": f.pnl[:, -1].std(ddof=1),
                 "Spread fijo": f.meta["fixed_spread"]})
fr = pd.DataFrame(rows)
fr.round(2).to_csv(OUT / "frontera_gamma.csv", index=False)
print("\nFrontera\n", fr.round(2))

# 3) Calibrado a BTC/USDT
cal = calibrate(load_or_fetch())
mpc = MarketParams(s0=cal["s0"], T=300, dt=0.1, sigma=cal["sigma"], A=cal["A"], k=cal["k"])
ca, cf = compare(mpc, gamma=0.002, n_paths=500, seed=42)
t3 = comparison_table(ca, cf)
m = cal["mid"].to_numpy()[-301:]
m = np.repeat(m, 10)[: mpc.n_steps + 1]
ra, rf = compare(MarketParams(s0=m[0], T=300, dt=0.1, sigma=cal["sigma"], A=cal["A"], k=cal["k"]),
                 gamma=0.002, n_paths=500, seed=42, mid=m)
t4 = comparison_table(ra, rf)
t3.round(2).to_csv(OUT / "btc_simulado.csv")
t4.round(2).to_csv(OUT / "btc_camino_real.csv")
print(f"\nCalibración: sigma={cal['sigma']:.3f} USD/√s, A={cal['A']:.2f}/s, k={cal['k']:.4f}/USD, "
      f"{cal['n_trades']} trades")
print("BTC simulado\n", t3.round(2), "\nBTC camino real\n", t4.round(2))

# Gráfico resumen
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
p = 0
ax[0, 0].plot(res_as.t, res_as.mid[p], color="gray", lw=1, label="Mid")
ax[0, 0].plot(res_as.t, res_as.ask[p], color="tab:red", lw=0.8, label="Ask A-S")
ax[0, 0].plot(res_as.t, res_as.bid[p], color="tab:green", lw=0.8, label="Bid A-S")
ax[0, 0].set_title("Un camino: precio y cotizaciones A-S"); ax[0, 0].legend()
ax[0, 1].plot(res_as.t, res_as.inventory[p], label="A-S")
ax[0, 1].plot(res_fx.t, res_fx.inventory[p], label="Spread fijo")
ax[0, 1].set_title("Inventario"); ax[0, 1].legend()
ax[1, 0].hist(res_as.pnl[:, -1], bins=40, alpha=0.6, label="A-S")
ax[1, 0].hist(res_fx.pnl[:, -1], bins=40, alpha=0.6, label="Spread fijo")
ax[1, 0].set_title("P&L final (1000 simulaciones, γ=0,1)"); ax[1, 0].legend()
ax[1, 1].plot(fr["AS desvío"], fr["AS media"], "o-", label="A-S")
ax[1, 1].plot(fr["Fijo desvío"], fr["Fijo media"], "s-", label="Spread fijo (mismo spread medio)")
for _, r in fr.iterrows():
    ax[1, 1].annotate(f"γ={r['gamma']:g}", (r["AS desvío"], r["AS media"]), fontsize=8)
ax[1, 1].set_xlabel("Desvío del P&L"); ax[1, 1].set_ylabel("P&L medio")
ax[1, 1].set_title("Riesgo-retorno según aversión al riesgo"); ax[1, 1].legend()
fig.tight_layout()
fig.savefig(OUT / "resumen.png", dpi=110)
print("\nGuardado en", OUT)
