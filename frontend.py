import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from Data.data_pull import (getSpotHistory, getExpiries, getChain, getRiskFreeRate, getHistoricalVol,
                             timeToExpiry, cleanChain, keepOtm, addImpliedVol)
from Pricing.blackScholes import calculateBlackScholes
from Pricing.binomial import calcBinOption
from Pricing.monte_carlo import calcMCOption
from Pricing.greeks import bsWithGreeks, calculateDelta, calculateGamma
from Pricing.implied_vol import calcImpliedVol

# PURPOSE OF THIS FILE
# A Streamlit front end. The user picks a ticker, expiry, strike and option type;
# the app prices it with several models, shows Black-Scholes Greeks, solves for
# implied volatility, and plots the volatility smile for the chosen expiry.
# Streamlit re-runs this whole script from the top on every widget change.

st.set_page_config(page_title="Options Pricer", layout="wide")
st.title("Options Pricing Tool")


# ---------- Cached data loaders ----------
# Without caching, every click would re-download from Yahoo and risk rate limiting.
@st.cache_data(ttl=300)
def loadSpot(ticker): return getSpotHistory(ticker)

@st.cache_data(ttl=300)
def loadExpiries(ticker): return getExpiries(ticker)

@st.cache_data(ttl=300)
def loadChain(ticker, expiry): return getChain(ticker, expiry)

@st.cache_data(ttl=3600)
def loadRate(): return getRiskFreeRate()

@st.cache_data(ttl=3600)
def loadHistVol(ticker): return getHistoricalVol(ticker)


# ---------- Sidebar: ticker, expiry, option ----------
ticker = st.sidebar.text_input("Ticker", "SPY").upper().strip()
try:
    spot = loadSpot(ticker)
    expiries = loadExpiries(ticker)
except Exception as e:  # network failure or unknown ticker: show a message, not a crash
    st.error(f"Could not load data for {ticker}: {e}")
    st.stop()
if not expiries:
    st.error(f"{ticker} has no listed options.")
    st.stop()

expiry = st.sidebar.selectbox("Expiry", expiries)
optType = st.sidebar.radio("Option type", ["call", "put"], horizontal=True)
riskFree = st.sidebar.number_input("Risk-free rate", value=round(loadRate(), 4),
                                   step=0.0025, format="%.4f")

T = timeToExpiry(expiry)
if T <= 0:
    st.error("That expiry has already passed.")
    st.stop()

# Clean the chain, then restrict to the chosen option type for the strike dropdown
cleaned = cleanChain(loadChain(ticker, expiry))
side = cleaned[cleaned["type"] == optType]
if side.empty:
    st.warning("No usable quotes for this expiry and type. Try another expiry.")
    st.stop()

strikes = side["strike"].tolist()
closest = int(np.argmin(np.abs(np.array(strikes) - spot)))   # default to the at-the-money strike
strike = st.sidebar.selectbox("Strike", strikes, index=closest)
marketMid = float(side[side["strike"] == strike].iloc[0]["mid"])

# ---------- Sidebar: volatility and model settings ----------
volSource = st.sidebar.radio("Volatility input",
                             ["Implied (this option)", "Historical (30d)", "Manual"])
if volSource.startswith("Implied"):
    try:
        vol = calcImpliedVol(marketMid, spot, strike, riskFree, T, optType)
    except ValueError as e:   # quote violates no-arbitrage bounds
        st.error(f"No implied volatility for this quote: {e}")
        st.stop()
elif volSource.startswith("Historical"):
    vol = loadHistVol(ticker)
else:
    vol = st.sidebar.slider("Volatility", 0.05, 1.5, 0.20, 0.01)

steps = st.sidebar.slider("Binomial steps", 50, 1000, 300, 50)
sims = st.sidebar.select_slider("Monte Carlo simulations",
                                [10_000, 50_000, 100_000, 200_000], value=100_000)

# ---------- Price with every model ----------
bsPrice = calculateBlackScholes(spot, strike, riskFree, T, vol, optType)
euroPrice = calcBinOption(spot, strike, riskFree, T, vol, optType, steps, False)
amerPrice = calcBinOption(spot, strike, riskFree, T, vol, optType, steps, True)
mcPrice, mcError = calcMCOption(spot, strike, riskFree, T, vol, optType, sims, True, 42)

# ---------- Header metrics ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"{ticker} spot", f"{spot:,.2f}")
c2.metric("Market mid price", f"{marketMid:.2f}")
c3.metric("Volatility used", f"{vol:.1%}")
c4.metric("Days to expiry", f"{T * 365:.1f}")

tabPrice, tabSmile, tabGreeks, tabChain = st.tabs(
    ["Pricing  and Greeks", "Volatility smile", "Greeks vs. spot", "Raw chain"])

# ---------- Tab 1: model prices and Black-Scholes Greeks ----------
with tabPrice:
    st.subheader("Model prices")
    prices = pd.DataFrame({
        "Model": ["Black-Scholes", "Binomial (European)", "Binomial (American)", "Monte Carlo"],
        "Price": [bsPrice, euroPrice, amerPrice, mcPrice],
    })
    prices["Difference vs. market mid"] = prices["Price"] - marketMid
    st.dataframe(prices.set_index("Model").style.format("{:.4f}"), use_container_width=True)
    st.caption(f"Monte Carlo standard error: {mcError:.4f}. "
               f"American minus European binomial = early-exercise premium: {amerPrice - euroPrice:.4f}.")

    if volSource.startswith("Implied"):
        st.info("With this option's own implied volatility as the input, Black-Scholes reproduces "
                "the market mid by construction. Compare the models against each other, or switch "
                "to historical volatility to see how a realized-vol price differs from the market.")

    st.subheader("Greeks (Black-Scholes, analytical)")
    greeks = bsWithGreeks(spot, strike, riskFree, T, vol, optType)
    g1, g2, g3, g4, g5 = st.columns(5)
    g1.metric("Delta", f"{greeks['delta']:.4f}")
    g2.metric("Gamma", f"{greeks['gamma']:.4f}")
    # Convert raw formula outputs into the units traders quote
    g3.metric("Vega (per vol pt)", f"{greeks['vega'] / 100:.4f}")
    g4.metric("Theta (per day)", f"{greeks['theta'] / 365:.4f}")
    g5.metric("Rho (per 1%)", f"{greeks['rho'] / 100:.4f}")
    st.caption("These are European Black-Scholes Greeks. For American options such as SPY, they "
               "are an approximation, and Monte Carlo and the tree don't have their own Greeks here.")

# ---------- Tab 2: volatility smile ----------
with tabSmile:
    # Use out-of-the-money options only: most liquid, cleanest implied vols
    smile = addImpliedVol(keepOtm(cleaned, spot), spot, riskFree, T)
    if smile.empty:
        st.warning("Not enough clean quotes to draw a smile for this expiry.")
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(smile["strike"], smile["iv"], "o-", label="This tool (mid prices)")
        if "impliedVolatility" in smile:
            ax.plot(smile["strike"], smile["impliedVolatility"], "x", alpha=0.6,
                    label="Yahoo reported")
        ax.axvline(spot, color="gray", linestyle=":", label="Spot")
        ax.axvline(strike, color="red", linestyle="--", label="Selected strike")
        ax.set_xlabel("Strike")
        ax.set_ylabel("Implied volatility")
        ax.legend()
        st.pyplot(fig)
        st.caption("Black-Scholes assumes one flat volatility across strikes. Real markets don't.")

# ---------- Tab 3: delta and gamma as the stock price moves ----------
with tabGreeks:
    spots = np.linspace(0.8 * spot, 1.2 * spot, 80)
    deltas = [calculateDelta(s, strike, riskFree, T, vol, optType) for s in spots]
    gammas = [calculateGamma(s, strike, riskFree, T, vol) for s in spots]
    left, right = st.columns(2)
    for col, values, label in ((left, deltas, "Delta"), (right, gammas, "Gamma")):
        fig, ax = plt.subplots()
        ax.plot(spots, values)
        ax.axvline(spot, color="gray", linestyle=":")
        ax.set_xlabel("Stock price")
        ax.set_title(label)
        col.pyplot(fig)

# ---------- Tab 4: the cleaned data ----------
with tabChain:
    st.dataframe(cleaned[["type", "strike", "bid", "ask", "mid", "volume", "openInterest"]],
                 use_container_width=True)