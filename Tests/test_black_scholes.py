from math import exp
from pytest import approx
from Pricing.blackScholes import calculateBlackScholes


def test_known_textbook_value():
    price = calculateBlackScholes(
        stockPrice=42, strikePrice=40, riskFree=0.10,
        timeTilMature=0.5, volatility=0.20, optionType="call",
    )
    assert price == approx(4.76, abs=0.01)


def test_put_call_parity():
    stockPrice, strikePrice, riskFree, timeTilMature, volatility = 100, 95, 0.03, 0.75, 0.25
    C = calculateBlackScholes(stockPrice, strikePrice, riskFree, timeTilMature, volatility, "call")
    P = calculateBlackScholes(stockPrice, strikePrice, riskFree, timeTilMature, volatility, "put")
    assert C - P == approx(stockPrice - strikePrice * exp(-riskFree * timeTilMature), abs=1e-9)


def test_call_increases_with_volatility():
    low = calculateBlackScholes(100, 100, 0.03, 1, 0.10, "call")
    high = calculateBlackScholes(100, 100, 0.03, 1, 0.40, "call")
    assert high > low