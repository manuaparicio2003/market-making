"""Simulador de market making: Avellaneda-Stoikov vs. spread fijo."""
from .model import as_quotes, fill_intensity, optimal_spread, reservation_price
from .simulator import MarketParams, SimResult, compare, run_strategy, simulate_mid
from .metrics import comparison_table, max_drawdown, summarize
