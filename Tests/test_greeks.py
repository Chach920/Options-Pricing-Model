import pytest
from pytest import approx
from Pricing.blackScholes import calculateBlackScholes as price
from Pricing import greeks

CASES = [
    (100, 100, 0.05, 1.0, 0.20),  
    (100, 90, 0.03, 0.5, 0.30),   
    (100, 120, 0.02, 2.0, 0.25),  
]


@pytest.mark.parametrize("S,K,r,T,vol", CASES)
def test_delta_put_call_identity(S, K, r, T, vol):
    call = greeks.calculateDelta(S, K, r, T, vol, "call")
    put = greeks.calculateDelta(S, K, r, T, vol, "put")
    assert call - put == approx(1.0, abs=1e-12)


@pytest.mark.parametrize("S,K,r,T,vol", CASES)
def test_delta_matches_finite_difference(S, K, r, T, vol):
    h = 0.01
    for opt in ("call", "put"):
        numeric = (price(S + h, K, r, T, vol, opt) - price(S - h, K, r, T, vol, opt)) / (2 * h)
        assert greeks.calculateDelta(S, K, r, T, vol, opt) == approx(numeric, abs=1e-6)


@pytest.mark.parametrize("S,K,r,T,vol", CASES)
def test_gamma_matches_finite_difference(S, K, r, T, vol):
    h = 0.01
    numeric = (price(S + h, K, r, T, vol) - 2 * price(S, K, r, T, vol) + price(S - h, K, r, T, vol)) / h**2
    assert greeks.calculateGamma(S, K, r, T, vol) == approx(numeric, abs=1e-5)


@pytest.mark.parametrize("S,K,r,T,vol", CASES)
def test_gamma_same_for_call_and_put(S, K, r, T, vol):
    h = 0.01
    def second_diff(opt):
        return (price(S + h, K, r, T, vol, opt) - 2 * price(S, K, r, T, vol, opt)
                + price(S - h, K, r, T, vol, opt)) / h**2
    assert second_diff("call") == approx(second_diff("put"), abs=1e-5)


@pytest.mark.parametrize("S,K,r,T,vol", CASES)
def test_vega_matches_finite_difference(S, K, r, T, vol):
    h = 1e-4
    numeric = (price(S, K, r, T, vol + h) - price(S, K, r, T, vol - h)) / (2 * h)
    assert greeks.calculateVega(S, K, r, T, vol) == approx(numeric, rel=1e-5)


@pytest.mark.parametrize("S,K,r,T,vol", CASES)
def test_theta_matches_finite_difference(S, K, r, T, vol):
    h = 1e-4
    for opt in ("call", "put"):
        # theta is the derivative with respect to calendar time, so T shrinking => minus sign
        numeric = -(price(S, K, r, T + h, vol, opt) - price(S, K, r, T - h, vol, opt)) / (2 * h)
        assert greeks.calculateTheta(S, K, r, T, vol, opt) == approx(numeric, rel=1e-5)


@pytest.mark.parametrize("S,K,r,T,vol", CASES)
def test_rho_matches_finite_difference(S, K, r, T, vol):
    h = 1e-4
    for opt in ("call", "put"):
        numeric = (price(S, K, r + h, T, vol, opt) - price(S, K, r - h, T, vol, opt)) / (2 * h)
        assert greeks.calculateRho(S, K, r, T, vol, opt) == approx(numeric, rel=1e-5)


@pytest.mark.parametrize("S,K,r,T,vol", CASES)
def test_black_scholes_pde(S, K, r, T, vol):
    for opt in ("call", "put"):
        lhs = (greeks.calculateTheta(S, K, r, T, vol, opt)
               + r * S * greeks.calculateDelta(S, K, r, T, vol, opt)
               + 0.5 * vol**2 * S**2 * greeks.calculateGamma(S, K, r, T, vol))
        assert lhs == approx(r * price(S, K, r, T, vol, opt), abs=1e-9)


@pytest.mark.parametrize("S,K,r,T,vol", CASES)
def test_taylor_pnl_approximation(S, K, r, T, vol):
    dS, dVol = 0.5, 0.005
    opt = "call"
    actual = price(S + dS, K, r, T, vol + dVol, opt) - price(S, K, r, T, vol, opt)
    predicted = (greeks.calculateDelta(S, K, r, T, vol, opt) * dS
                 + 0.5 * greeks.calculateGamma(S, K, r, T, vol) * dS**2
                 + greeks.calculateVega(S, K, r, T, vol) * dVol)
    assert predicted == approx(actual, abs=0.01)


def test_invalid_option_raises():
    with pytest.raises(ValueError):
        greeks.calculateDelta(100, 100, 0.05, 1, 0.2, "banana")