import math as m
import numpy as np


def calcBinOption(stockPrice: float, strikePrice: float, riskFree: float, timeTilMature: float,
                  volatility: float, optionType: str = "call", steps: int = 500,
                  american: bool = False) -> float:
    if optionType not in ("call", "put"):
        raise ValueError("optionType must be 'call' or 'put'")
    if steps < 1:
        raise ValueError("steps must be at least 1")

    dt: float = timeTilMature / steps
    u: float = m.exp(volatility * m.sqrt(dt))
    d: float = 1 / u
    p: float = (m.exp(riskFree * dt) - d) / (u - d)
    discount: float = m.exp(-riskFree * dt)

    if not (0 < p < 1):
        raise ValueError("Risk-neutral probability outside (0, 1); increase steps or check inputs")

    def payoff(price):
        if optionType == "call":
            return np.maximum(price - strikePrice, 0)
        return np.maximum(strikePrice - price, 0)

    j = np.arange(steps + 1)
    values = payoff(stockPrice * u**j * d**(steps - j))

    for i in range(steps - 1, -1, -1):
        values = discount * (p * values[1:i + 2] + (1 - p) * values[0:i + 1])
        if american:
            j = np.arange(i + 1)
            values = np.maximum(values, payoff(stockPrice * u**j * d**(i - j)))

    return float(values[0])