from math import exp

import pytest
from pytest import approx
from Pricing.blackScholes import calculateBlackScholes
from Pricing.monte_carlo import calcMCOption, calcMCAsianOption

stockPrice, strikePrice, riskFree, timeTilMature, volatility = 100, 100, 0.05, 1.0, 0.20

SEED = 42

@pytest.mark.parametrize("option", ["call", "put"])
def test_mc_close_to_black_scholes(option):
    price, se = calcMCOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                             option, simulations=200_000, seed=SEED)
    bs = calculateBlackScholes(stockPrice, strikePrice, riskFree, timeTilMature, volatility, option)
    assert abs(price - bs) < 4 * se


@pytest.mark.parametrize("option", ["call", "put"])
def test_antithetic_close_to_black_scholes(option):
    price, se = calcMCOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                             option, simulations=200_000, antithetic=True, seed=SEED)
    bs = calculateBlackScholes(stockPrice, strikePrice, riskFree, timeTilMature, volatility, option)
    assert abs(price - bs) < 4 * se


def test_put_call_parity_in_monte_carlo():
    call, _ = calcMCOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                           "call", simulations=200_000, seed=SEED)
    put, _ = calcMCOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                          "put", simulations=200_000, seed=SEED)
    assert call - put == approx(stockPrice - strikePrice * exp(-riskFree * timeTilMature), abs=0.1)


def test_standard_error_shrinks_with_more_simulations():
    _, seSmall = calcMCOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                              "call", simulations=10_000, seed=SEED)
    _, seLarge = calcMCOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                              "call", simulations=160_000, seed=SEED)
    assert seLarge < seSmall
    assert seSmall / seLarge == approx(4.0, rel=0.2)


def test_antithetic_reduces_standard_error():
    _, plainSE = calcMCOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                              "call", simulations=200_000, antithetic=False, seed=SEED)
    _, antiSE = calcMCOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                             "call", simulations=200_000, antithetic=True, seed=SEED)
    assert antiSE < plainSE


def test_same_seed_gives_same_result():
    first = calcMCOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                         "call", simulations=10_000, seed=123)
    second = calcMCOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                          "call", simulations=10_000, seed=123)
    assert first == second


def test_different_seeds_give_different_results():
    first, _ = calcMCOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                            "call", simulations=10_000, seed=1)
    second, _ = calcMCOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                             "call", simulations=10_000, seed=2)
    assert first != second


def test_asian_with_one_step_equals_european():
    price, se = calcMCAsianOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                                  "call", simulations=200_000, steps=1, seed=SEED)
    bs = calculateBlackScholes(stockPrice, strikePrice, riskFree, timeTilMature, volatility, "call")
    assert abs(price - bs) < 4 * se


def test_asian_call_cheaper_than_european_call():
    asian, _ = calcMCAsianOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                                 "call", simulations=100_000, steps=50, seed=SEED)
    european = calculateBlackScholes(stockPrice, strikePrice, riskFree, timeTilMature, volatility, "call")
    assert asian < european


def test_asian_price_is_positive():
    price, _ = calcMCAsianOption(stockPrice, strikePrice, riskFree, timeTilMature, volatility,
                                 "put", simulations=50_000, steps=20, seed=SEED)
    assert price > 0


def test_invalid_option_raises():
    with pytest.raises(ValueError):
        calcMCOption(100, 100, 0.05, 1, 0.2, "banana")


def test_too_few_simulations_raises():
    with pytest.raises(ValueError):
        calcMCOption(100, 100, 0.05, 1, 0.2, "call", simulations=1)


def test_nonpositive_volatility_raises():
    with pytest.raises(ValueError):
        calcMCOption(100, 100, 0.05, 1, 0.0, "call")


def test_nonpositive_maturity_raises():
    with pytest.raises(ValueError):
        calcMCOption(100, 100, 0.05, 0, 0.2, "call")


def test_asian_zero_steps_raises():
    with pytest.raises(ValueError):
        calcMCAsianOption(100, 100, 0.05, 1, 0.2, "call", steps=0)