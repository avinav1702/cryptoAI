"""Technical indicator calculations.

Pure Python / numpy — no external data needed.
All functions accept a list of closing prices and return indicator values.
"""

from __future__ import annotations

import math
from langchain_core.tools import tool


# ---------------------------------------------------------------------------
# Core maths helpers (no external deps)
# ---------------------------------------------------------------------------

def _sma(prices: list[float], period: int) -> list[float]:
    """Simple Moving Average."""
    result = []
    for i in range(len(prices)):
        if i < period - 1:
            result.append(float("nan"))
        else:
            result.append(sum(prices[i - period + 1 : i + 1]) / period)
    return result


def _ema(prices: list[float], period: int) -> list[float]:
    """Exponential Moving Average."""
    k = 2 / (period + 1)
    result: list[float] = []
    for i, p in enumerate(prices):
        if i == 0:
            result.append(p)
        else:
            result.append(p * k + result[-1] * (1 - k))
    return result


def _rsi(prices: list[float], period: int = 14) -> float:
    """Relative Strength Index (last value)."""
    if len(prices) < period + 1:
        return 50.0
    gains, losses = [], []
    for i in range(1, len(prices)):
        diff = prices[i] - prices[i - 1]
        gains.append(max(diff, 0))
        losses.append(max(-diff, 0))
    avg_gain = sum(gains[-period:]) / period
    avg_loss = sum(losses[-period:]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100 - (100 / (1 + rs)), 2)


def _macd(prices: list[float]) -> dict:
    """MACD line, signal line, and histogram (last value each)."""
    if len(prices) < 26:
        return {"macd_line": 0.0, "signal_line": 0.0, "histogram": 0.0}
    ema12 = _ema(prices, 12)
    ema26 = _ema(prices, 26)
    macd_line = [a - b for a, b in zip(ema12, ema26)]
    signal = _ema(macd_line, 9)
    hist = macd_line[-1] - signal[-1]
    return {
        "macd_line": round(macd_line[-1], 4),
        "signal_line": round(signal[-1], 4),
        "histogram": round(hist, 4),
    }


def _bollinger_bands(prices: list[float], period: int = 20, num_std: float = 2.0) -> dict:
    """Bollinger Bands (last value)."""
    if len(prices) < period:
        p = prices[-1] if prices else 0
        return {"upper": p, "middle": p, "lower": p, "bandwidth": 0.0}
    window = prices[-period:]
    sma = sum(window) / period
    variance = sum((x - sma) ** 2 for x in window) / period
    std = math.sqrt(variance)
    upper = sma + num_std * std
    lower = sma - num_std * std
    bandwidth = (upper - lower) / sma if sma else 0
    return {
        "upper": round(upper, 4),
        "middle": round(sma, 4),
        "lower": round(lower, 4),
        "bandwidth": round(bandwidth, 4),
    }


def _support_resistance(prices: list[float], lookback: int = 20) -> dict:
    """Rough support and resistance from recent high/low."""
    window = prices[-lookback:] if len(prices) >= lookback else prices
    return {
        "support": round(min(window), 4),
        "resistance": round(max(window), 4),
    }


# ---------------------------------------------------------------------------
# LangChain tool
# ---------------------------------------------------------------------------

@tool
def compute_indicators(price_history: list[float]) -> dict:
    """Compute key technical indicators from a list of closing prices.

    Args:
        price_history: List of historical closing prices, oldest first.

    Returns:
        Dict containing RSI, MACD, Bollinger Bands, SMAs, support/resistance,
        trend direction, and a signal strength summary.
    """
    if not price_history or len(price_history) < 2:
        return {"error": "Not enough price data (need at least 2 data points)"}

    prices = [float(p) for p in price_history]
    current = prices[-1]
    prev = prices[0]
    overall_change_pct = ((current - prev) / prev * 100) if prev else 0

    rsi = _rsi(prices)
    macd = _macd(prices)
    bb = _bollinger_bands(prices)
    sr = _support_resistance(prices)
    sma20 = _sma(prices, min(20, len(prices)))[-1]
    sma50 = _sma(prices, min(50, len(prices)))[-1]

    # Simple trend classification
    if current > sma20 > sma50:
        trend = "UPTREND"
    elif current < sma20 < sma50:
        trend = "DOWNTREND"
    else:
        trend = "SIDEWAYS"

    # Momentum signal
    momentum_signals = []
    if rsi < 30:
        momentum_signals.append("RSI oversold — potential bounce")
    elif rsi > 70:
        momentum_signals.append("RSI overbought — potential pullback")

    if macd["histogram"] > 0:
        momentum_signals.append("MACD bullish crossover")
    elif macd["histogram"] < 0:
        momentum_signals.append("MACD bearish crossover")

    if current < bb["lower"]:
        momentum_signals.append("Price below lower Bollinger Band — oversold")
    elif current > bb["upper"]:
        momentum_signals.append("Price above upper Bollinger Band — overbought")

    # Aggregate signal strength: simple scoring
    bull_points = 0
    bear_points = 0
    if rsi < 45:
        bear_points += 1
    elif rsi > 55:
        bull_points += 1
    if macd["histogram"] > 0:
        bull_points += 1
    else:
        bear_points += 1
    if trend == "UPTREND":
        bull_points += 2
    elif trend == "DOWNTREND":
        bear_points += 2
    if current > bb["middle"]:
        bull_points += 1
    else:
        bear_points += 1

    total = bull_points + bear_points or 1
    signal_strength = round(bull_points / total, 2)   # 0 = full bear, 1 = full bull

    return {
        "current_price": current,
        "overall_change_pct": round(overall_change_pct, 2),
        "trend": trend,
        "rsi": rsi,
        "macd": macd,
        "bollinger_bands": bb,
        "support_resistance": sr,
        "sma_20": round(sma20, 4),
        "sma_50": round(sma50, 4),
        "momentum_signals": momentum_signals,
        "signal_strength": signal_strength,  # 0-1, higher = more bullish
    }
