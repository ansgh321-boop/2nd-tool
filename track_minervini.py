import os
from io import StringIO
from datetime import datetime
import requests
import pandas as pd
import yfinance as yf


def get_sp500_info() -> pd.DataFrame:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    tables = pd.read_html(StringIO(response.text))
    df = tables[0][["Symbol", "Security", "GICS Sector"]].copy()
    df["Ticker"] = df["Symbol"].str.replace(".", "-", regex=False)
    return df[["Ticker", "Security", "GICS Sector"]]


def screen_minervini(sp500_df: pd.DataFrame) -> pd.DataFrame:
    tickers = sp500_df["Ticker"].tolist()
    sector_map = dict(zip(sp500_df["Ticker"], sp500_df["GICS Sector"]))
    name_map = dict(zip(sp500_df["Ticker"], sp500_df["Security"]))

    data = yf.download(
        tickers,
        period="15mo",
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    high_df = data["High"]
    low_df = data["Low"]
    close_df = data["Close"]
    vol_df = data["Volume"]

    latest_date = close_df.dropna(how="all").index[-1].strftime("%Y-%m-%d")
    results = []

    ret_6m = (close_df.iloc[-1] / close_df.iloc[-126] - 1) * 100
    rs_ranks = ret_6m.rank(pct=True) * 100

    for ticker in tickers:
        if ticker not in close_df.columns:
            continue

        t_df = pd.DataFrame({
            "High": high_df[ticker],
            "Low": low_df[ticker],
            "Close": close_df[ticker],
            "Volume": vol_df[ticker],
        }).dropna()

        if len(t_df) < 252:
            continue

        close = t_df["Close"]
        high = t_df["High"]
        low = t_df["Low"]
        vol = t_df["Volume"]

        ma50 = close.rolling(window=50).mean()
        ma150 = close.rolling(window=150).mean()
        ma200 = close.rolling(window=200).mean()

        c_now = float(close.iloc[-1])
        c_prev = float(close.iloc[-2])
        m50 = float(ma50.iloc[-1])
        m150 = float(ma150.iloc[-1])
        m200 = float(ma200.iloc[-1])
        m200_1m_ago = float(ma200.iloc[-22])

        high_52w = float(high.iloc[-252:].max())
        low_52w = float(low.iloc[-252:].min())
        rs_score = float(rs_ranks.get(ticker, 0))

        # 미너비니 트렌드 템플릿 8가지 조건
        cond1 = (c_now > m150) and (c_now > m200)
        cond2 = m150 > m200
        cond3 = m200 > m200_1m_ago
        cond4 = (m50 > m150) and (m50 > m200)
        cond5 = c_now > m50
        cond6 = c_now >= (low_52w * 1.30)
        cond7 = c_now >= (high_52w * 0.75)
        cond8 = rs_score >= 70.0

        trend_template_ok = all([cond1, cond2, cond3, cond4, cond5, cond6, cond7, cond8])

        # VCP(변동성 축소) 징후 체크
        daily_range_pct = ((high - low) / close) * 100
        range_10d = float(daily_range_pct.iloc[-10:].mean())
        range_prev20d = float(daily_range_pct.iloc[-30:-10].mean())
        vol_5d = float(vol.iloc[-5:].mean())
        vol_50d = float(vol.iloc[-50:].mean())

        vcp_contraction = (range_10d < range_prev20d * 0.85) and (vol_5d < vol_50d * 0.85)

        if trend_template_ok and vcp_contraction:
            status = "최우선 후보 (트렌드 + VCP 수축)"
            priority = 1
        elif trend_template_ok:
            status = "트렌드 충족 (2단계 상승추세)"
            priority = 2
        else:
            status = ""
            priority = 9

        pct_from_high = ((c_now - high_52w) / high_52w) * 100
        pct_from_low = ((c_now - low_52w) / low_52w) * 100
        change_pct = ((c_now - c_prev) / c_prev) * 100

        results.append({
            "Priority": priority,
            "Date": latest_date,
            "Ticker": ticker,
            "Name": name_map.get(ticker, ""),
            "Sector": sector_map.get(ticker, ""),
            "Status": status,
            "Close": round(c_now, 2),
            "Change(%)": round(change_pct, 2),
            "RS_Rank": round(rs_score, 1),
            "From_52W_High(%)": round(pct_from_high, 2),
            "From_52W_Low(%)": round(pct_from_low, 2),
            "MA50": round(m50, 2),
            "MA150": round(m150, 2),
            "MA200": round(m200, 2),
            "VCP_Sign": vcp_contraction,
        })

    df = pd.DataFrame(results)
    # 1순위(최우선 후보) 먼저 정렬 후, 각 그룹 내에서 RS_Rank(상대강도) 높은 순 정렬
    df = df.sort_values(by=["Priority", "RS_Rank"], ascending=[True, False]).reset_index(drop=True)
    return df.drop(columns=["Priority"])


def main():
    print("S&P 500 종목 목록을 불러오는 중...")
    sp500_df = get_sp500_info()
    result_df = screen_minervini(sp500_df)

    os.makedirs("data_minervini", exist_ok=True)
    trade_date = (
        result_df["Date"].iloc[0]
        if not result_df.empty
        else datetime.now().strftime("%Y-%m-%d")
    )

    # 조건 충족 종목 중 최우선 후보 위주 상위 10개만 추출
    top10_df = result_df[result_df["Status"] != ""].head(10).copy()

    top10_df.to_csv(f"data_minervini/top10_{trade_date}.csv", index=False, encoding="utf-8-sig")
    top10_df.to_csv("data_minervini/latest_candidates.csv", index=False, encoding="utf-8-sig")

    print(f"\n저장 완료: 최우선 후보 상위 {len(top10_df)}개 추출")
    if not top10_df.empty:
        cols = [
            "Ticker", "Sector", "Status", "Close",
            "RS_Rank", "From_52W_High(%)", "From_52W_Low(%)"
        ]
        print("\n[미너비니 최우선 후보 TOP 10]")
        print(top10_df[cols].to_string(index=False))
    else:
        print("\n오늘 조건을 충족한 종목이 없습니다.")


if __name__ == "__main__":
    main()
