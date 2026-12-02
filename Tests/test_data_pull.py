import pandas as pd
from Data.data_pull import cleanChain, keepOtm, timeToExpiry


def makeRaw():
    return pd.DataFrame([
        (100, "call",  5.0,  5.2,   10,  100),   
        (105, "call",  0.0,  0.1,   10,  100),   
        (110, "call",  1.0,  3.0,   10,  100),   
        (95,  "put",   2.0,  2.1,    0,    0),   
        (90,  "put",   1.0,  1.1,    5,   50),   
        (120, "call",  2.0,  1.9,   10,  100),   
        (90,  "call", 10.0, 10.2,    1,   10),   
        (110, "put",  10.0, 10.2,    1,   10),   
    ], columns=["strike", "type", "bid", "ask", "volume", "openInterest"])


def test_clean_drops_bad_quotes():
    cleaned = cleanChain(makeRaw())
    assert len(cleaned) == 4
    assert set(zip(cleaned["strike"], cleaned["type"])) == {
        (100, "call"), (90, "put"), (90, "call"), (110, "put")
    }


def test_clean_adds_mid_price():
    cleaned = cleanChain(makeRaw())
    row = cleaned[(cleaned["strike"] == 100) & (cleaned["type"] == "call")].iloc[0]
    assert row["mid"] == 5.1


def test_keep_otm_removes_in_the_money():
    otm = keepOtm(cleanChain(makeRaw()), spot=100)
    assert set(zip(otm["strike"], otm["type"])) == {(100, "call"), (90, "put")}


def test_expired_date_gives_zero():
    assert timeToExpiry("2000-01-01") == 0.0


def test_future_date_gives_positive_time():
    assert timeToExpiry("2100-01-01") > 50