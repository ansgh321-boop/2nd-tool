import os
from io import StringIO
from datetime import datetime
import requests
import pandas as pd
import yfinance as yf

HIGH_VOL_SECTORS = {
    "Information Technology",
    "Communication Services",
    "Consumer Discretionary",
}


def get_sp500_info() -> pd.DataFrame:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    tables = pd.read_html(StringIO(response.text))
    df = tables[0][["Symbol", "Security", "GICS Sector"]].copy()
    df["Ticker"] = df["Symbol"].str.replace(".", "-", regex=False)
    return df[["Ticker", "Security", "GICS Sector"]]


def screen_sp500(sp500_df: pd.DataFrame) -> pd.DataFrame:
    tickers = sp500_df["Ticker"].tolist()
    sector_map = dict(zip(sp500_df["Ticker"], sp500_df["GICS Sector"]))
    name_map = dict(zip(sp500_df["Ticker"], sp500_df["Security"]))

    data = yf.download(
        tickers,
        period="6mo",
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    open_df = data["Open"]
    high_df = data["High"]
    low_df = data["Low"]
    close_df = data["Close"]

    latest_date = close_df.dropna(how="all").index[-1].strftime("%Y-%m-%d")
    results = []

    for ticker in tickers:
        if ticker not in close_df.columns:
            continue

        t_df = pd.DataFrame({
            "Open": open_df[ticker],
            "High": high_df[ticker],
            "Low": low_df[ticker],
            "Close": close_df[ticker],
        }).dropna()

        if len(t_df) < 55:
            continue

        close = t_df["Close"]
        ma20 = close.rolling(window=20).mean()
        ma50 = close.rolling(window=50).mean()
        disp20 = (close / ma20) * 100

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        hist = macd_line - signal_line

        sector = sector_map.get(ticker, "")
        threshold = 90.0 if sector in HIGH_VOL_SECTORS else 95.0

        oversold_3d = bool((disp20.iloc[-3:] <= threshold).all())
        macd_shrinking = bool((hist.iloc[-1] < 0) and (hist.iloc[-1] > hist.iloc[-2]))

        o, h, l, c = t_df.iloc[-1][["Open", "High", "Low", "Close"]]
        prev_l = float(t_df.iloc[-2]["Low"])
        candle_range = float(h - l)
        lower_wick = float(min(o, c) - l)
        body = float(abs(c - o))

        is_long_lower_wick = (
            candle_range > 0
            and (lower_wick / candle_range) >= 0.35
            and lower_wick >= body
        )
        is_bullish_hold = (c > o) and (l >= prev_l * 0.995)
        candle_ok = bool(is_long_lower_wick or is_bullish_hold)

        if oversold_3d and macd_shrinking and candle_ok:
            status = "매수 후보 (전 조건 충족)"
        elif oversold_3d and macd_shrinking:
            status = "관심 (3일 과매도 + MACD 축소)"
        elif oversold_3d:
            status = "관찰 (3일 과매도 유지)"
        else:
            status = ""

        last_close = float(close.iloc[-1])
        prev_close = float(close.iloc[-2])
        change_pct = ((last_close - prev_close) / prev_close) * 100

        results.append({
            "Date": latest_date,
            "Ticker": ticker,
            "Name": name_map.get(ticker, ""),
            "Sector": sector,
            "Status": status,
            "Close": round(last_close, 2),
            "Low(손절참고)": round(float(l), 2),
            "MA20(매도목표)": round(float(ma20.iloc[-1]), 2),
            "MA50": round(float(ma50.iloc[-1]), 2),
            "Change(%)": round(change_pct, 2),
            "Disp20": round(float(disp20.iloc[-1]), 2),
            "Disp20_Threshold": threshold,
            "Oversold_3D": oversold_3d,
            "MACD_Hist": round(float(hist.iloc[-1]), 4),
            "MACD_Shrinking": macd_shrinking,
            "Candle_OK": candle_ok,
        })

    df = pd.DataFrame(results)
    return df.sort_values(by="Disp20", ascending=True).reset_index(drop=True)


def main():
    print("S&P 500 종목 목록을 불러오는 중...")
    sp500_df = get_sp500_info()
    result_df = screen_sp500(sp500_df)

    os.makedirs("data_disparity", exist_ok=True)
    trade_date = (
        result_df["Date"].iloc[0]
        if not result_df.empty
        else datetime.now().strftime("%Y-%m-%d")
    )

    candidates_df = result_df[result_df["Status"] != ""].copy()
    candidates_df.to_csv(f"data_disparity/candidates_{trade_date}.csv", index=False, encoding="utf-8-sig")
    candidates_df.to_csv("data_disparity/latest_candidates.csv", index=False, encoding="utf-8-sig")
    print(f"저장 완료: 후보 {len(candidates_df)}개")


if __name__ == "__main__":
    main()
