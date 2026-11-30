"""Fórmulas cerradas del modelo Avellaneda-Stoikov (2008).

Notación:
    s      precio medio (mid)
    q      inventario (positivo = largo)
    gamma  aversión al riesgo del market maker
    sigma  volatilidad del mid (en unidades de precio por raíz de unidad de tiempo)
    k      cuán rápido cae la probabilidad de ejecución al alejarse del mid
    A      intensidad base de llegada de órdenes (órdenes por unidad de tiempo)
    tau    tiempo restante hasta el cierre, T - t
"""
from __future__ import annotations

import numpy as np


def reservation_price(s, q, gamma, sigma, tau):
    """Precio de indiferencia: r = s - q * gamma * sigma^2 * tau.

    Con inventario largo el market maker "valúa" el activo por debajo del mid,
    así baja sus cotizaciones y es más probable que le compren (descarga riesgo).
    """
    return s - q * gamma * sigma**2 * tau


def optimal_spread(gamma, sigma, k, tau):
    """Spread total óptimo: gamma*sigma^2*tau + (2/gamma)*ln(1 + gamma/k).

    Primer término: compensación por riesgo de inventario (crece con vol y plazo).
    Segundo término: poder de mercado; con libro poco profundo (k chico) conviene
    cotizar más ancho. Cuando gamma -> 0 el spread tiende a 2/k.
    """
    gamma = np.asarray(gamma, dtype=float)
    small = gamma < 1e-12
    g = np.where(small, 1.0, gamma)
    spread = g * sigma**2 * tau + (2.0 / g) * np.log1p(g / k)
    return np.where(small, 2.0 / k, spread)


def as_quotes(s, q, gamma, sigma, k, tau):
    """Cotizaciones (bid, ask) de Avellaneda-Stoikov, centradas en el precio de reserva."""
    r = reservation_price(s, q, gamma, sigma, tau)
    half = optimal_spread(gamma, sigma, k, tau) / 2.0
    return r - half, r + half


def fill_intensity(delta, A, k):
    """Intensidad de Poisson de ejecución a distancia delta del mid: A * exp(-k * delta)."""
    return A * np.exp(-k * np.asarray(delta, dtype=float))
