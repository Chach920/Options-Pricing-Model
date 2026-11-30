from math import sqrt, exp
from scipy.stats import norm
from Pricing.blackScholes import getDs, calculateBlackScholes


def _checkOption(option: str) -> None:
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")


def calculateDelta(stockPrice, strikePrice, riskFree, timeTilMature, volatility, option="call") -> float:
    _checkOption(option)
    d1, _ = getDs(stockPrice, strikePrice, riskFree, timeTilMature, volatility)
    return norm.cdf(d1) if option == "call" else norm.cdf(d1) - 1


def calculateGamma(stockPrice, strikePrice, riskFree, timeTilMature, volatility) -> float:
    d1, _ = getDs(stockPrice, strikePrice, riskFree, timeTilMature, volatility)
    return norm.pdf(d1) / (stockPrice * volatility * sqrt(timeTilMature))


def calculateVega(stockPrice, strikePrice, riskFree, timeTilMature, volatility) -> float:
    d1, _ = getDs(stockPrice, strikePrice, riskFree, timeTilMature, volatility)
    return stockPrice * norm.pdf(d1) * sqrt(timeTilMature)


def calculateTheta(stockPrice, strikePrice, riskFree, timeTilMature, volatility, option="call") -> float:
    _checkOption(option)
    d1, d2 = getDs(stockPrice, strikePrice, riskFree, timeTilMature, volatility)
    decay = -stockPrice * norm.pdf(d1) * volatility / (2 * sqrt(timeTilMature))
    carry = riskFree * strikePrice * exp(-riskFree * timeTilMature)
    if option == "call":
        return decay - carry * norm.cdf(d2)
    return decay + carry * norm.cdf(-d2)


def calculateRho(stockPrice, strikePrice, riskFree, timeTilMature, volatility, option="call") -> float:
    _checkOption(option)
    _, d2 = getDs(stockPrice, strikePrice, riskFree, timeTilMature, volatility)
    base = strikePrice * timeTilMature * exp(-riskFree * timeTilMature)
    return base * norm.cdf(d2) if option == "call" else -base * norm.cdf(-d2)


def bsWithGreeks(stockPrice, strikePrice, riskFree, timeTilMature, volatility, option="call") -> dict:
    args = (stockPrice, strikePrice, riskFree, timeTilMature, volatility)
    return {
        "price": calculateBlackScholes(*args, option),
        "delta": calculateDelta(*args, option),
        "gamma": calculateGamma(*args),
        "vega": calculateVega(*args),
        "theta": calculateTheta(*args, option),
        "rho": calculateRho(*args, option),
    }