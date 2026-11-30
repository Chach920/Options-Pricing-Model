from math import sqrt, log, exp
from scipy.stats import norm


def getDs(stockPrice, strikePrice, riskFree, timeTilMature, volatility) -> tuple[float, float]:
    d1 = (log(stockPrice / strikePrice)
          + (riskFree + volatility**2 / 2) * timeTilMature) / (volatility * sqrt(timeTilMature))
    d2 = d1 - volatility * sqrt(timeTilMature)
    return d1, d2


def calculateBlackScholes(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                          optionType: str = "call") -> float:
    if optionType not in ("call", "put"):
        raise ValueError("optionType must be 'call' or 'put'")

    d1, d2 = getDs(stockPrice, strikePrice, riskFree, timeTilMature, volatility)
    discountedStrike = strikePrice * exp(-riskFree * timeTilMature)

    if optionType == "call":
        return stockPrice * norm.cdf(d1) - discountedStrike * norm.cdf(d2)
    return discountedStrike * norm.cdf(-d2) - stockPrice * norm.cdf(-d1)