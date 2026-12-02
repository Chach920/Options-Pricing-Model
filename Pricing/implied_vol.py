import math as m
from scipy.optimize import brentq
from Pricing.blackScholes import calculateBlackScholes
from Pricing.greeks import calculateVega

VOL_LOW = 1e-6
VOL_HIGH = 5.0


def priceBounds(stockPrice, strikePrice, riskFree, timeTilMature, optionType):
    discountedStrike = strikePrice * m.exp(-riskFree * timeTilMature)
    if optionType == "call":
        return max(stockPrice - discountedStrike, 0.0), stockPrice
    return max(discountedStrike - stockPrice, 0.0), discountedStrike


def brent(marketPrice, stockPrice, strikePrice, riskFree, timeTilMature, optionType) -> float:
    def difference(vol):
        return calculateBlackScholes(stockPrice, strikePrice, riskFree, timeTilMature, vol, optionType) - marketPrice
    try:
        return brentq(difference, VOL_LOW, VOL_HIGH, xtol=1e-12)
    except ValueError:
        raise ValueError("No implied volatility found between 0.0001% and 500%")


def newton(marketPrice, stockPrice, strikePrice, riskFree, timeTilMature, optionType,
            tol: float, maxIter: int) -> float:
    
    vol = 0.2  
    for _ in range(maxIter):
        price = calculateBlackScholes(stockPrice, strikePrice, riskFree, timeTilMature, vol, optionType)
        vega = calculateVega(stockPrice, strikePrice, riskFree, timeTilMature, vol)
        if vega < 1e-10:
            break  
        step = (price - marketPrice) / vega
        vol -= step
        if not (VOL_LOW < vol < VOL_HIGH):
            break  
        if abs(step) < tol:
            return vol 
    return brent(marketPrice, stockPrice, strikePrice, riskFree, timeTilMature, optionType)


def calcImpliedVol(marketPrice: float, stockPrice: float, strikePrice: float, riskFree: float,
                   timeTilMature: float, optionType: str = "call", method: str = "newton",
                   tol: float = 1e-10, maxIter: int = 100) -> float:
    
    if optionType not in ("call", "put"):
        raise ValueError("optionType must be 'call' or 'put'")
    if method not in ("newton", "brent"):
        raise ValueError("method must be 'newton' or 'brent'")
    if stockPrice <= 0 or strikePrice <= 0 or timeTilMature <= 0:
        raise ValueError("stockPrice, strikePrice and timeTilMature must be positive")

    lower, upper = priceBounds(stockPrice, strikePrice, riskFree, timeTilMature, optionType)
    if not (lower < marketPrice < upper):
        raise ValueError(
            f"marketPrice {marketPrice} outside no-arbitrage bounds ({lower:.4f}, {upper:.4f})"
        )

    if method == "brent":
        return brent(marketPrice, stockPrice, strikePrice, riskFree, timeTilMature, optionType)
    return newton(marketPrice, stockPrice, strikePrice, riskFree, timeTilMature, optionType, tol, maxIter)