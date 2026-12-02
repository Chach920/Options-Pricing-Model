import yfinance as yf
import numpy as np
import pandas as pd

from Pricing.implied_vol import calcImpliedVol

def getSpotHistory(ticker: str) -> float:
    history = yf.Ticker(ticker).history(period = '5d')
    if history.empty:
        raise('No price data found for ticker value entered')
    return float(history["Close"].iloc[-1])

def getExpiries(ticker: str) -> list[str]:
    return (yf.Ticker(ticker)).options

def getChain(ticker: str, expiry: str) -> pd.DataFrame:
    """Calls and puts for one expiry in a single table, with a 'type' column."""
    chain = yf.Ticker(ticker).option_chain(expiry)
    calls = chain.calls.assign(type="call")
    puts = chain.puts.assign(type="put")
    return pd.concat([calls, puts], ignore_index=True)


def getRiskFreeRate(default: float = 0.04) -> float:
    """13-week Treasury bill yield (Yahoo ticker ^IRX, quoted in percent).
    Falls back to a default so the app still works if the lookup fails."""
    try:
        history = yf.Ticker("^IRX").history(period="5d")
        return float(history["Close"].iloc[-1]) / 100
    except Exception:
        return default


def getHistoricalVol(ticker: str, days: int = 30) -> float:
    """Annualized volatility of daily log returns over the last `days` trading days."""
    closes = yf.Ticker(ticker).history(period="6mo")["Close"]
    logReturns = np.log(closes / closes.shift(1)).dropna()
    return float(logReturns.tail(days).std(ddof=1) * np.sqrt(252))

def timeToExpiry(expiry: str) -> float:
    """Years until expiry (assumed 4pm New York time). Returns 0.0 if already expired."""
    now = pd.Timestamp.now(tz="America/New_York")
    expiryTime = pd.Timestamp(expiry, tz="America/New_York") + pd.Timedelta(hours=16)
    seconds = (expiryTime - now).total_seconds()
    return max(seconds, 0.0) / (365 * 24 * 3600)


def cleanChain(raw: pd.DataFrame, minOpenInterest: int = 1, maxSpreadPct: float = 0.5) -> pd.DataFrame:
    df = raw.copy()
    df = df[(df["bid"] > 0) & (df["ask"] > df["bid"])]
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df = df[(df["ask"] - df["bid"]) / df["mid"] <= maxSpreadPct]
    active = (df["volume"].fillna(0) > 0) | (df["openInterest"].fillna(0) >= minOpenInterest)
    return df[active].sort_values(["type", "strike"]).reset_index(drop=True)


def keepOtm(df: pd.DataFrame, spot: float) -> pd.DataFrame:
    isOtmCall = (df["type"] == "call") & (df["strike"] >= spot)
    isOtmPut = (df["type"] == "put") & (df["strike"] <= spot)
    return df[isOtmCall | isOtmPut].sort_values("strike").reset_index(drop=True)


def addImpliedVol(df: pd.DataFrame, spot: float, riskFree: float, T: float) -> pd.DataFrame:
    out = df.copy()
    if out.empty:
        out["iv"] = pd.Series(dtype=float)
        return out

    def solve(row):
        try:
            return calcImpliedVol(row["mid"], spot, row["strike"], riskFree, T, row["type"])
        except ValueError:
            return float("nan")

    out["iv"] = out.apply(solve, axis=1)
    return out.dropna(subset=["iv"]).reset_index(drop=True)