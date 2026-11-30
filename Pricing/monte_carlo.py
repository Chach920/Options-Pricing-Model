import math as m
import numpy as np

def _validate(stockPrice, strikePrice, timeTilMature, volatility, optionType, simulations):
    if optionType not in ("call", "put"):
        raise ValueError("optionType must be 'call' or 'put'")
    if simulations < 2:
        raise ValueError("simulations must be at least 2")
    if stockPrice <= 0 or strikePrice <= 0:
        raise ValueError("stockPrice and strikePrice must be positive")
    if timeTilMature <= 0:
        raise ValueError("timeTilMature must be positive")
    if volatility <= 0:
        raise ValueError("volatility must be positive")


def _payoff(prices, strikePrice, optionType):
    if optionType == "call":
        return np.maximum(prices - strikePrice, 0)
    return np.maximum(strikePrice - prices, 0)


def calcMCOption(stockPrice: float, strikePrice: float, riskFree: float, timeTilMature: float,
                 volatility: float, optionType: str = "call", simulations: int = 100_000,
                 antithetic: bool = False, seed: int | None = None) -> tuple[float, float]:
    _validate(stockPrice, strikePrice, timeTilMature, volatility, optionType, simulations)

    rng = np.random.default_rng(seed)

    drift: float = (riskFree - 0.5 * volatility**2) * timeTilMature
    diffusion: float = volatility * m.sqrt(timeTilMature)

    if antithetic:
        half: int = simulations // 2
        Z = rng.standard_normal(half)
        payoffUp = _payoff(stockPrice * np.exp(drift + diffusion * Z), strikePrice, optionType)
        payoffDown = _payoff(stockPrice * np.exp(drift - diffusion * Z), strikePrice, optionType)
        
        samples = 0.5 * (payoffUp + payoffDown)
    else:
        Z = rng.standard_normal(simulations)
        samples = _payoff(stockPrice * np.exp(drift + diffusion * Z), strikePrice, optionType)

    discount: float = m.exp(-riskFree * timeTilMature)

    price: float = discount * float(samples.mean())

    standardError: float = discount * float(samples.std(ddof=1)) / m.sqrt(len(samples))

    return price, standardError


def calcMCAsianOption(stockPrice: float, strikePrice: float, riskFree: float, timeTilMature: float,
                      volatility: float, optionType: str = "call", simulations: int = 100_000,
                      steps: int = 50, seed: int | None = None) -> tuple[float, float]:
    
    _validate(stockPrice, strikePrice, timeTilMature, volatility, optionType, simulations)
    if steps < 1:
        raise ValueError("steps must be at least 1")

    rng = np.random.default_rng(seed)

    dt: float = timeTilMature / steps

    Z = rng.standard_normal((simulations, steps))

    logIncrements = (riskFree - 0.5 * volatility**2) * dt + volatility * m.sqrt(dt) * Z
    paths = stockPrice * np.exp(np.cumsum(logIncrements, axis=1))

    averagePrices = paths.mean(axis=1)

    samples = _payoff(averagePrices, strikePrice, optionType)

    discount: float = m.exp(-riskFree * timeTilMature)
    price: float = discount * float(samples.mean())
    standardError: float = discount * float(samples.std(ddof=1)) / m.sqrt(simulations)

    return price, standardError