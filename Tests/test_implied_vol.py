import pytest
from math import exp
from pytest import approx
from Pricing.blackScholes import calculateBlackScholes
from Pricing.implied_vol import calcImpliedVol


stockPrice, riskFree = 100, 0.05


@pytest.mark.parametrize("method", ["newton", "brent"])
@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("strikePrice", [90, 100, 110])      
@pytest.mark.parametrize("timeTilMature", [0.5, 1.0])
@pytest.mark.parametrize("trueVol", [0.1, 0.2, 0.4, 0.8])
def test_round_trip(method, option, strikePrice, timeTilMature, trueVol):
    price = calculateBlackScholes(stockPrice, strikePrice, riskFree, timeTilMature, trueVol, option)
    solved = calcImpliedVol(price, stockPrice, strikePrice, riskFree, timeTilMature, option, method)
    assert solved == approx(trueVol, abs=1e-6)


def test_newton_and_brent_agree():
    price = calculateBlackScholes(100, 100, 0.05, 1.0, 0.3, "call")
    newton = calcImpliedVol(price, 100, 100, 0.05, 1.0, "call", "newton")
    brent = calcImpliedVol(price, 100, 100, 0.05, 1.0, "call", "brent")
    assert newton == approx(brent, abs=1e-8)


def test_hard_case_far_otm_short_dated():
    price = calculateBlackScholes(100, 150, 0.05, 0.25, 0.3, "call")
    assert calcImpliedVol(price, 100, 150, 0.05, 0.25, "call", "newton") == approx(0.3, abs=1e-6)

def test_higher_price_means_higher_implied_vol():
    low = calcImpliedVol(5.0, 100, 100, 0.05, 1.0, "call")
    high = calcImpliedVol(12.0, 100, 100, 0.05, 1.0, "call")
    assert high > low


def test_call_and_put_same_strike_give_same_vol():
    callPrice = calculateBlackScholes(100, 105, 0.05, 1.0, 0.3, "call")
    putPrice = calculateBlackScholes(100, 105, 0.05, 1.0, 0.3, "put")
    callVol = calcImpliedVol(callPrice, 100, 105, 0.05, 1.0, "call")
    putVol = calcImpliedVol(putPrice, 100, 105, 0.05, 1.0, "put")
    assert callVol == approx(putVol, abs=1e-6)


def test_price_below_intrinsic_raises():
    with pytest.raises(ValueError):
        calcImpliedVol(5.0, 100, 80, 0.05, 1.0, "call")


def test_price_above_upper_bound_raises():
    with pytest.raises(ValueError):
        calcImpliedVol(150.0, 100, 100, 0.05, 1.0, "call")


def test_zero_price_raises():
    with pytest.raises(ValueError):
        calcImpliedVol(0.0, 100, 120, 0.05, 1.0, "call")


def test_put_upper_bound_raises():
    with pytest.raises(ValueError):
        calcImpliedVol(100.0, 100, 100, 0.05, 1.0, "put")


def test_invalid_option_raises():
    with pytest.raises(ValueError):
        calcImpliedVol(10.0, 100, 100, 0.05, 1.0, "banana")


def test_invalid_method_raises():
    with pytest.raises(ValueError):
        calcImpliedVol(10.0, 100, 100, 0.05, 1.0, "call", "guess")


def test_nonpositive_maturity_raises():
    with pytest.raises(ValueError):
        calcImpliedVol(10.0, 100, 100, 0.05, 0.0, "call")