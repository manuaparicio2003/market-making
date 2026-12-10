"""App interactiva: Avellaneda-Stoikov vs. spread fijo.

Correr desde esta carpeta con:  streamlit run app.py
"""
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Recargar el motor en cada ejecución (evita módulos viejos en memoria tras un redeploy).
for _m in [m for m in sys.modules if m == "mm" or m.startswith("mm.")]:
    del sys.modules[_m]
from mm import MarketParams, comparison_table, compare, reservation_price  # noqa: E402
from mm.calibration import calibrate, load_or_fetch  # noqa: E402

st.set_page_config(page_title="Market making: Avellaneda-Stoikov", layout="wide")
st.title("Market making: Avellaneda-Stoikov vs. spread fijo")
st.caption("Un market maker cotiza compra y venta; gana el spread pero carga riesgo de inventario. "
           "A-S corre sus precios según el inventario para descargarlo; la estrategia ingenua no.")


@st.cache_data(show_spinner="Calibrando con trades de BTC/USDT…")
def get_calibration(refresh: bool):
    try:
        trades = load_or_fetch(refresh=refresh)
    except Exception:  # sin acceso a Binance (p. ej. servidor en EE.UU.): usar la muestra guardada
        if not refresh:
            raise
        st.warning("No se pudo conectar con Binance desde este servidor; uso la muestra guardada.")
        trades = load_or_fetch(refresh=False)
    c = calibrate(trades)
    return {k: c[k] for k in ("sigma", "A", "k", "s0", "n_trades", "seconds")}, c["curve"], c["mid"]


with st.sidebar:
    mode = st.radio("Mercado", ["Paper (Avellaneda-Stoikov 2008)", "Calibrado a BTC/USDT (Binance)"])
    calibrated = mode.startswith("Calibrado")
    if calibrated:
        refresh = st.button("Bajar datos nuevos de Binance")
        cal, curve, real_mid = get_calibration(refresh)
        st.success(f"{cal['n_trades']:,} trades en {cal['seconds']/60:.0f} min · "
                   f"σ={cal['sigma']:.2f} USD/√s · A={cal['A']:.1f}/s · k={cal['k']:.3f}/USD")
        use_real = st.checkbox("Usar el camino real del precio (últimos 5 min)", value=False)
        T, dt, s0 = 300.0, 0.1, cal["s0"]
        sigma = st.slider("Volatilidad σ (USD/√s)", 0.5, 10.0, float(round(cal["sigma"], 2)), 0.1)
        A = st.slider("Intensidad de órdenes A (trades/s)", 1.0, 30.0, float(round(cal["A"], 1)), 0.5)
        k = st.slider("Sensibilidad a la distancia k (1/USD)", 0.05, 1.0, float(round(cal["k"], 3)), 0.01)
        gamma = st.select_slider("Aversión al riesgo γ",
                                 options=[0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
                                 value=0.002)
    else:
        use_real = False
        T, dt, s0 = 1.0, 0.005, 100.0
        sigma = st.slider("Volatilidad σ", 0.5, 5.0, 2.0, 0.1)
        A = st.slider("Intensidad de órdenes A", 20.0, 300.0, 140.0, 10.0)
        k = st.slider("Sensibilidad a la distancia k", 0.3, 5.0, 1.5, 0.1)
        gamma = st.select_slider("Aversión al riesgo γ",
                                 options=[0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0], value=0.1)
    auto_spread = st.checkbox("Spread fijo = spread promedio de A-S", value=True,
                              help="Así ambas estrategias cobran lo mismo y la diferencia es sólo el manejo de inventario.")
    fixed = None if auto_spread else st.number_input("Spread fijo (total)", 0.01, 500.0,
                                                     1.5 if not calibrated else 12.0)
    q_lim = st.number_input("Límite de inventario (0 = sin límite)", 0, 1000, 0)
    n_paths = st.slider("Simulaciones Monte Carlo", 100, 2000, 500, 100)
    seed = st.number_input("Semilla", 0, 10_000, 42)

mp = MarketParams(s0=s0, T=T, dt=dt, sigma=sigma, A=A, k=k)
mid_path = None
if use_real:
    m = real_mid.to_numpy()[-int(T) - 1:]
    mid_path = np.repeat(m, int(round(1 / dt)))[: mp.n_steps + 1]
    mp.s0 = float(mid_path[0])

res_as, res_fx = compare(mp, gamma=gamma, fixed_spread=fixed, n_paths=n_paths, seed=int(seed),
                         q_max=q_lim or None, mid=mid_path)

table = comparison_table(res_as, res_fx)
c1, c2, c3, c4 = st.columns(4)
for col, name in zip((c1, c2, c3, c4), ["P&L medio", "Desvío P&L", "Sharpe (media/desvío)", "Desvío inventario final"]):
    a, f = table.loc[name]
    col.metric(name + " · A-S", f"{a:,.2f}", f"{a - f:+,.2f} vs. fijo",
               delta_color="normal" if name in ("P&L medio", "Sharpe (media/desvío)") else "inverse")
st.caption(f"Spread fijo usado: {res_fx.meta['fixed_spread']:.3f} · horizonte {T:g} "
           f"{'segundos' if calibrated else '(1 jornada)'} · {n_paths} simulaciones con los mismos números aleatorios")

path = st.slider("Camino de ejemplo", 0, n_paths - 1, 0)
t = res_as.t
fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                    subplot_titles=("Precio y cotizaciones A-S", "Inventario", "P&L (mark-to-market)"))
fig.add_trace(go.Scatter(x=t, y=res_as.mid[path], name="Mid", line=dict(color="#888888", width=1)), 1, 1)
fig.add_trace(go.Scatter(x=t, y=res_as.ask[path], name="Ask A-S", line=dict(color="#d62728", width=1)), 1, 1)
fig.add_trace(go.Scatter(x=t, y=res_as.bid[path], name="Bid A-S", line=dict(color="#2ca02c", width=1)), 1, 1)
tau = mp.T - t
fig.add_trace(go.Scatter(x=t, y=reservation_price(res_as.mid[path], res_as.inventory[path], gamma, sigma, tau),
                         name="Precio de reserva", line=dict(color="#9467bd", dash="dot", width=1)), 1, 1)
for res, name, color in ((res_as, "A-S", "#1f77b4"), (res_fx, "Spread fijo", "#ff7f0e")):
    fig.add_trace(go.Scatter(x=t, y=res.inventory[path], name=f"Inventario {name}", line=dict(color=color)), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=res.pnl[path], name=f"P&L {name}", line=dict(color=color)), 3, 1)
fig.update_layout(height=750, margin=dict(t=40, b=20), legend=dict(orientation="h", y=-0.05))
st.plotly_chart(fig, width="stretch")

left, right = st.columns(2)
with left:
    st.subheader("Distribución del P&L final")
    h = go.Figure()
    h.add_trace(go.Histogram(x=res_as.pnl[:, -1], name="A-S", opacity=0.6, marker_color="#1f77b4"))
    h.add_trace(go.Histogram(x=res_fx.pnl[:, -1], name="Spread fijo", opacity=0.6, marker_color="#ff7f0e"))
    h.update_layout(barmode="overlay", height=380, margin=dict(t=10))
    st.plotly_chart(h, width="stretch")
with right:
    st.subheader("Tabla comparativa")
    st.dataframe(table.style.format("{:,.2f}"), width="stretch")

if calibrated:
    st.subheader("Calibración: ¿qué tan seguido te ejecutan a cada distancia del mid?")
    g = go.Figure()
    g.add_trace(go.Scatter(x=curve["delta"], y=curve["lambda"], mode="markers", name="Empírico (Binance)"))
    g.add_trace(go.Scatter(x=curve["delta"], y=cal["A"] * np.exp(-cal["k"] * curve["delta"]),
                           name="Ajuste A·e^(−kδ)"))
    g.update_layout(xaxis_title="Distancia al mid δ (USD)", yaxis_title="Trades/s que llegan a ≥ δ",
                    yaxis_type="log", height=380, margin=dict(t=10))
    st.plotly_chart(g, width="stretch")
    st.info("Supuestos fuertes: cada trade que llega a tu precio te ejecuta 1 BTC, sin cola, sin comisiones "
            "y sin selección adversa. Los montos absolutos de P&L son irreales; lo que importa es la "
            "comparación de riesgo entre estrategias.")
