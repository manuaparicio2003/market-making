# Simulador de market making: Avellaneda-Stoikov vs. spread fijo

**App en vivo:** https://market-making-avellaneda-stoikov.streamlit.app

## El problema financiero

Un market maker cotiza a la vez un precio de compra (bid) y uno de venta (ask) y gana
el **spread** cada vez que alguien le opera de los dos lados. Mientras tanto acumula
**inventario**: si le venden más de lo que le compran queda largo, y si el precio cae
pierde. El dilema es este:

- Cotizar **cerca** del precio medio da más operaciones (más spread cobrado), pero
  también más inventario y más riesgo de precio.
- Cotizar **lejos** da menos riesgo, pero casi no le ejecutan.

La pregunta es dónde poner el bid y el ask en cada momento, según el inventario que
ya tiene y el tiempo que falta para cerrar.

## El método

### Mercado simulado
- El **precio medio** (mid) sigue un movimiento browniano aritmético: `ds = σ dW`.
- Las **órdenes de los demás** llegan como un proceso de Poisson. Una orden límite a
  distancia `δ` del mid se ejecuta con intensidad `λ(δ) = A·e^(−kδ)`. `A` mide cuánta
  actividad hay y `k` cuán rápido cae la probabilidad de ejecución al alejarse.

### Avellaneda-Stoikov (2008)
Un market maker con utilidad exponencial (aversión al riesgo `γ`) resuelve un
problema de control óptimo, y la solución tiene dos piezas:

1. **Precio de reserva** (el "precio justo" para *él*, dado su inventario `q`):
   `r = s − q·γ·σ²·(T−t)`.
   Si está largo, valúa el activo por debajo del mid, así que baja las dos cotizaciones:
   el bid queda menos atractivo, el ask más atractivo, y se descarga.
2. **Spread óptimo**: `δᵃ + δᵇ = γσ²(T−t) + (2/γ)·ln(1 + γ/k)`.
   El primer término es una prima por riesgo de inventario, que crece con la
   volatilidad y con el tiempo que falta. El segundo es poder de mercado: si el libro
   es poco profundo (`k` chico) conviene cotizar más ancho.

Las cotizaciones son `r ± spread/2`, es decir, centradas en el precio de reserva y no en el mid.

### Estrategia de comparación
**Spread fijo simétrico** alrededor del mid, que ignora el inventario. Por defecto usa el
**mismo spread promedio** que A-S, así que las dos cobran lo mismo por operación y la
diferencia sale sólo del manejo del inventario.

Para que la comparación sea justa, las dos estrategias enfrentan **exactamente el mismo
mercado**: mismos caminos de precio y mismos sorteos de llegada de órdenes (*common
random numbers*), en 1.000 simulaciones Monte Carlo.

### Calibración con datos reales (Binance BTC/USDT vía `ccxt`)
Bajamos 30 minutos de trades públicos (18.512 trades):
- **σ** sale del desvío de los cambios de precio de 1 segundo: **3,74 USD/√s**, que
  equivale a ~35% anual, razonable para BTC.
- **A y k**: para cada trade medimos a qué distancia del mid vigente llegó. `λ(δ)` es
  la cantidad de trades por segundo que llegaron a una distancia de al menos `δ`, que es
  la tasa a la que te ejecutarían una orden parada ahí. Ajustamos
  `log λ = log A − kδ` y obtenemos **A = 10,4 trades/s, k = 0,26 por USD**.

## Resultados

### 1. Parámetros del paper (s₀=100, σ=2, A=140, k=1,5, T=1, γ=0,1)

| | Avellaneda-Stoikov | Spread fijo |
|---|---:|---:|
| P&L medio | 57,15 | 61,32 |
| Desvío P&L | **6,37** | 12,51 |
| Sharpe (media/desvío) | **8,97** | 4,90 |
| Drawdown máximo medio | **1,25** | 5,70 |
| Desvío inventario final | **2,99** | 7,96 |
| \|Inventario\| máximo medio | **4,08** | 9,56 |

**Lectura:** A-S resigna ~7% de ganancia media pero **reduce el riesgo a la mitad**:
el Sharpe casi se duplica y el drawdown cae a una cuarta parte. Es el mismo resultado
cualitativo del paper (allí: 62,9 ± 5,9 contra 67,2 ± 13,4). Nuestros niveles son ~9%
más bajos porque usamos la probabilidad exacta de Poisson `1−e^(−λdt)` en lugar de la
aproximación `λdt` del paper, que sobreestima las ejecuciones.

### 2. Frontera riesgo-retorno según γ

![Resumen](results/resumen.png)

Al subir `γ` la estrategia A-S recorre una **frontera eficiente**: con γ → 0 coincide con
el spread fijo, y a medida que γ sube cambia un poco de retorno por mucho menos riesgo.
Con γ=0,05, por ejemplo, el P&L medio baja apenas de 61 a 59, pero el desvío cae de 12 a 6,8.
Para cualquier nivel de riesgo, A-S domina al spread fijo (tabla completa en
`results/frontera_gamma.csv`).

### 3. Calibrado a BTC/USDT (horizonte 5 minutos, γ=0,002)

| | A-S (simulado) | Fijo (simulado) | A-S (camino real) | Fijo (camino real) |
|---|---:|---:|---:|---:|
| Desvío P&L | **159** | 1.339 | **161** | 637 |
| Sharpe | **37** | 5,3 | **37** | 11 |
| Drawdown máx. medio | **18** | 765 | **26** | 590 |
| Desvío inventario final (BTC) | **4,4** | 30,9 | **4,3** | 30,1 |

En "camino real" el precio medio sigue el recorrido **real** de BTC en los últimos 5
minutos de la muestra, y sólo se simulan las llegadas de órdenes. La conclusión se
mantiene: A-S mantiene el inventario acotado (±4 BTC contra ±30) y por eso el P&L es
mucho más estable.

> ⚠️ **Los montos absolutos del caso BTC no son realistas.** El modelo supone que cada
> trade que llega a tu precio te ejecuta 1 BTC entero, sin cola de prioridad, sin
> comisiones y sin **selección adversa** (en la realidad, te ejecutan justo cuando el
> precio está por moverse en tu contra). Lo que vale es la comparación de **riesgo**
> entre las dos estrategias, no el P&L en dólares.

## Limitaciones y próximos pasos
- **Selección adversa:** hoy las llegadas de órdenes son independientes del precio.
  Un paso natural es correlacionarlas con el desbalance del libro (order flow imbalance).
- **Comisiones y rebates** de maker, tick mínimo y cola de prioridad.
- **Horizonte infinito:** la versión de Guéant-Lehalle-Fernández-Tapia (2013) da
  cotizaciones estacionarias con límite de inventario, que es más realista para un desk 24/7.
- Backtest con **libro de órdenes completo** (L2) en lugar de sólo trades.

## Cómo correrlo

Desde esta carpeta, con las librerías de `requirements.txt` instaladas
(`pip install -r requirements.txt`):

```bash
streamlit run app.py
```

```bash
python run_experiments.py
```

```bash
pytest tests
```

Para bajar datos nuevos de Binance: `python -m mm.calibration`, o el botón "Bajar datos
nuevos" en la app. Si el servidor no tiene acceso a Binance (Binance bloquea EE.UU.,
donde corre Streamlit Cloud), la app usa la muestra guardada en `data/`.

## Estructura
- `mm/model.py`: fórmulas cerradas (precio de reserva, spread óptimo, intensidad).
- `mm/simulator.py`: mercado simulado y motor de las estrategias.
- `mm/metrics.py`: P&L, Sharpe, drawdown e inventario.
- `mm/calibration.py`: descarga de Binance (ccxt) y estimación de σ, A y k.
- `app.py`: app interactiva. `run_experiments.py`: genera `results/`.
- `tests/`: 19 tests. Validan las fórmulas contra cuentas a mano, que la frecuencia
  de ejecuciones coincida con Poisson, que la contabilidad del P&L cierre, que la
  calibración recupere parámetros conocidos y que se replique el orden de magnitud
  del paper.
- `data/BTCUSDT_trades.csv`: muestra de trades usada (datos públicos).

## Referencia
Avellaneda, M. y Stoikov, S. (2008). *High-frequency trading in a limit order book.*
Quantitative Finance, 8(3), 217–224.
