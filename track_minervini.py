import os
from datetime import datetime
from io import StringIO
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

ET_TZ = ZoneInfo("America/New_York")
OUTPUT_DIR = "data_minervini"
TOP_N = 10

# 2026 퀀트 실증 VCP 정밀 기준
STRICT_BOX_MAX_PCT = 8.5       # 최근 10일 전체 박스권 진폭 8.5% 이하
STRICT_VOL_RATIO_MAX = 75.0    # 최근 5일 평균 거래량 < 50일 평균의 75%
BASIC_VOL_RATIO_MAX = 85.0     # 일반 VCP 거래량 기준 (85%)
RANGE_CONTRACT_RATIO = 0.85    # 최근 10일 일평균 진폭 < 직전 20일 평균의 85%

# 인수합병(M&A) 피인수 고정주 차단 하한선 (PTC 같은 함정 제외)
MIN_BOX_10D_PCT = 1.5          # 최근 10일 전체 박스권 진폭 최소 1.5% 이상
MIN_ADR_20D_PCT = 0.8          # 최근 20일 평균 일중 변동폭(ADR) 최소 0.8% 이상


def get_sp500_info() -> pd.DataFrame:
    """위키피디아에서 최신 S&P 500 종목 티커와 섹터 정보를 가져옵니다."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    tables = pd.read_html(StringIO(response.text))
    for tbl in tables:
        sym = next((c for c in tbl.columns if "Symbol" in str(c)), None)
        sec = next((c for c in tbl.columns if "Security" in str(c)), None)
        gics = next((c for c in tbl.columns if "GICS Sector" in str(c)), None)
        if sym and sec and gics and len(tbl) >= 450:
            df = tbl[[sym, sec, gics]].copy()
            df.columns = ["Symbol", "Security", "GICS Sector"]
            df["Ticker"] = df["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)
            df["Security"] = df["Security"].astype(str).str.strip()
            df["GICS Sector"] = df["GICS Sector"].astype(str).str.strip()
            return df[["Ticker", "Security", "GICS Sector"]].drop_duplicates(subset=["Ticker"])
    raise ValueError("S&P 500 종목 테이블 추출 실패")


def is_us_market_open_now() -> tuple[bool, datetime.date]:
    """현재 미국 정규장(09:30~16:00 ET) 진행 중인지 판별합니다."""
    now_et = datetime.now(ET_TZ)
    market_open = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
    is_open = (now_et.weekday() < 5) and (market_open <= now_et < market_close)
    return is_open, now_et.date()


def extract_ticker_df(data: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    """yfinance 버전에 무관하게 단일 종목 OHLCV DataFrame을 안전하게 추출합니다."""
    try:
        if not isinstance(data.columns, pd.MultiIndex):
            return data[["Open", "High", "Low", "Close", "Volume"]].dropna()

        lvl0 = set(data.columns.get_level_values(0))
        if "Close" in lvl0 and ticker in data["Close"].columns:
            return pd.DataFrame({
                "Open": data["Open"][ticker],
                "High": data["High"][ticker],
                "Low": data["Low"][ticker],
                "Close": data["Close"][ticker],
                "Volume": data["Volume"][ticker],
            }).dropna()
        if ticker in lvl0:
            return data[ticker][["Open", "High", "Low", "Close", "Volume"]].dropna()
    except Exception:
        return None
    return None


def screen_minervini(sp500_df: pd.DataFrame) -> pd.DataFrame:
    """미너비니 트렌드 템플릿 8조건 + 정밀 VCP + 피인수 고정주 차단"""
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

    if data is None or data.empty:
        return pd.DataFrame()

    is_open_now, et_today = is_us_market_open_now()

    cleaned_map: dict[str, pd.DataFrame] = {}
    ret_6m_map: dict[str, float] = {}
    latest_date = et_today.strftime("%Y-%m-%d")

    for ticker in tickers:
        t_df = extract_ticker_df(data, ticker)
        if t_df is None or len(t_df) < 253:
            continue
        cleaned_map[ticker] = t_df
        c_series = t_df["Close"]
        ret_6m_map[ticker] = (float(c_series.iloc[-1]) / float(c_series.iloc[-126]) - 1.0) * 100.0
        latest_date = t_df.index[-1].strftime("%Y-%m-%d")

    if not cleaned_map:
        return pd.DataFrame()

    rs_ranks = pd.Series(ret_6m_map).rank(pct=True) * 100.0
    results = []

    for ticker, t_df in cleaned_map.items():
        close = t_df["Close"]
        high = t_df["High"]
        low = t_df["Low"]

        # 장중 스캔 착시 방지: 정규장 진행 중 당일 미완성 봉은 VCP·피벗 계산에서 제외(T-1 확정봉 사용)
        last_idx = t_df.index[-1]
        last_bar_date = last_idx.tz_convert(ET_TZ).date() if getattr(last_idx, "tzinfo", None) else last_idx.date()
        if is_open_now and last_bar_date == et_today:
            comp_df = t_df.iloc[:-1]
        else:
            comp_df = t_df

        if len(comp_df) < 252:
            continue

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
        rs_score = float(rs_ranks.get(ticker, 0.0))

        # --- 미너비니 트렌드 템플릿 8가지 핵심 조건 ---
        cond1 = (c_now > m150) and (c_now > m200)
        cond2 = m150 > m200
        cond3 = m200 > m200_1m_ago
        cond4 = (m50 > m150) and (m50 > m200)
        cond5 = c_now > m50
        cond6 = c_now >= (low_52w * 1.30)
        cond7 = c_now >= (high_52w * 0.75)
        cond8 = rs_score >= 70.0
        trend_template_ok = all([cond1, cond2, cond3, cond4, cond5, cond6, cond7, cond8])

        # --- 2026 실증 VCP 정밀 필터 (완성봉 T-1 기준) ---
        c_high = comp_df["High"]
        c_low = comp_df["Low"]
        c_close = comp_df["Close"]
        c_vol = comp_df["Volume"]

        daily_range_pct = ((c_high - c_low) / c_close) * 100.0
        range_10d = float(daily_range_pct.iloc[-10:].mean())
        range_prev20d = float(daily_range_pct.iloc[-30:-10].mean())
        range_contract = range_10d < (range_prev20d * RANGE_CONTRACT_RATIO)

        # 1) 최근 10일 전체 박스권 진폭 (1.5% 이상 ~ 8.5% 이하)
        box_high_10d = float(c_high.iloc[-10:].max())
        box_low_10d = float(c_low.iloc[-10:].min())
        comp_last_close = float(c_close.iloc[-1])
        box_range_10d_pct = ((box_high_10d - box_low_10d) / comp_last_close) * 100.0 if comp_last_close > 0 else 99.0

        # 2) 20일 ADR(%) 및 피인수/가격고정주 차단 필터
        adr_series = ((c_high - c_low) / c_low.replace(0, pd.NA)) * 100.0
        adr_20d = float(adr_series.iloc[-20:].mean())
        not_pinned = (box_range_10d_pct >= MIN_BOX_10D_PCT) and (adr_20d >= MIN_ADR_20D_PCT)
        box_tight = (MIN_BOX_10D_PCT <= box_range_10d_pct <= STRICT_BOX_MAX_PCT)

        # 3) 계단식 저점 이탈 차단 (최근 10일 저점 >= 직전 20일 구간 저점)
        low_prev20d = float(c_low.iloc[-30:-10].min())
        no_cascading_low = box_low_10d >= low_prev20d

        # 4) 거래량 완전 고갈 (최근 5일 평균 < 50일 평균 75%)
        vol_5d = float(c_vol.iloc[-5:].mean())
        vol_50d = float(c_vol.iloc[-50:].mean())
        vol_5d_ratio = (vol_5d / vol_50d * 100.0) if vol_50d > 0 else 100.0
        vol_dry_strict = vol_5d_ratio < STRICT_VOL_RATIO_MAX
        vol_dry_basic = vol_5d_ratio < BASIC_VOL_RATIO_MAX

        vcp_strict = not_pinned and no_cascading_low and range_contract and box_tight and vol_dry_strict
        vcp_basic = not_pinned and no_cascading_low and range_contract and vol_dry_basic

        # 완성봉 기준 15일 피벗가 및 현재가 대비 피벗 거리(%)
        pivot_15d = float(c_high.iloc[-15:].max())
        pivot_gap_pct = ((c_now / pivot_15d) - 1.0) * 100.0 if pivot_15d > 0 else 0.0

        # 등급 분류 (피인수 고정주 및 계단식 저점 이탈 종목은 자동 탈락)
        if trend_template_ok and vcp_strict:
            priority = 0
            status = "★최우선 후보 (정밀VCP · 발사대기)"
        elif trend_template_ok and vcp_basic:
            priority = 1
            status = "최우선 후보 (일반VCP · 저점지지)"
        elif trend_template_ok and no_cascading_low and not_pinned:
            priority = 2
            status = "트렌드 충족 (저점지지 · 수축대기)"
        else:
            priority = 9
            status = ""

        pct_from_high = ((c_now - high_52w) / high_52w) * 100.0
        pct_from_low = ((c_now - low_52w) / low_52w) * 100.0
        change_pct = ((c_now - c_prev) / c_prev) * 100.0

        results.append({
            "Date": latest_date,
            "Ticker": ticker,
            "Name": name_map.get(ticker, ""),
            "Sector": sector_map.get(ticker, ""),
            "Priority": priority,
            "Status": status,
            "Close": round(c_now, 2),
            "Change(%)": round(change_pct, 2),
            "RS_Rank": round(rs_score, 1),
            "Pivot_15D": round(pivot_15d, 2),
            "Pivot_Gap(%)": round(pivot_gap_pct, 2),
            "VCP_Low": round(box_low_10d, 2),
            "Box_10D(%)": round(box_range_10d_pct, 2),
            "Vol_5D_Ratio(%)": round(vol_5d_ratio, 1),
            "ADR_20D(%)": round(adr_20d, 2),
            "From_52W_High(%)": round(pct_from_high, 2),
            "From_52W_Low(%)": round(pct_from_low, 2),
            "MA50": round(m50, 2),
            "MA150": round(m150, 2),
            "MA200": round(m200, 2),
            "VCP_Sign": vcp_strict,
            "No_Cascading_Low": no_cascading_low,
            "Not_Pinned": not_pinned,
        })

    df = pd.DataFrame(results)
    if df.empty:
        return df
    return df.sort_values(by=["Priority", "RS_Rank"], ascending=[True, False]).reset_index(drop=True)


def main():
    print("S&P 500 종목 목록을 불러오는 중...")
    sp500_df = get_sp500_info()
    print(f"총 {len(sp500_df)}개 종목 미너비니 SEPA 정밀 VCP 분석 시작...")

    result_df = screen_minervini(sp500_df)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    output_cols = [
        "Date", "Ticker", "Name", "Sector", "Status",
        "Close", "Change(%)", "RS_Rank",
        "Pivot_15D", "Pivot_Gap(%)", "VCP_Low",
        "Box_10D(%)", "Vol_5D_Ratio(%)",
        "From_52W_High(%)", "From_52W_Low(%)",
        "MA50", "MA150", "MA200", "VCP_Sign",
    ]

    if result_df.empty:
        trade_date = datetime.now(ET_TZ).strftime("%Y-%m-%d")
        empty_df = pd.DataFrame(columns=output_cols)
        empty_df.to_csv(f"{OUTPUT_DIR}/latest_candidates.csv", index=False, encoding="utf-8-sig")
        print("데이터 수집 결과가 비어 있습니다.")
        return

    trade_date = str(result_df["Date"].iloc[0])
    candidates_df = result_df[result_df["Status"] != ""].copy()
    pinned_excluded = result_df[~result_df["Not_Pinned"]]["Ticker"].tolist()
    top10_df = candidates_df.head(TOP_N)[output_cols] if not candidates_df.empty else pd.DataFrame(columns=output_cols)

    result_df.to_csv(f"{OUTPUT_DIR}/minervini_all_{trade_date}.csv", index=False, encoding="utf-8-sig")
    top10_df.to_csv(f"{OUTPUT_DIR}/top10_{trade_date}.csv", index=False, encoding="utf-8-sig")
    top10_df.to_csv(f"{OUTPUT_DIR}/latest_candidates.csv", index=False, encoding="utf-8-sig")

    strict_cnt = int((candidates_df["Priority"] == 0).sum()) if not candidates_df.empty else 0
    basic_cnt = int((candidates_df["Priority"] == 1).sum()) if not candidates_df.empty else 0
    print(
        f"\n저장 완료: {OUTPUT_DIR}/latest_candidates.csv "
        f"(전체 {len(result_df)}개 / 피인수·고정주 제외 {len(pinned_excluded)}개: {pinned_excluded[:5]} / "
        f"후보 {len(candidates_df)}개 [정밀VCP {strict_cnt} · 일반VCP {basic_cnt}] → TOP {len(top10_df)} 저장)"
    )

    if not top10_df.empty:
        view_cols = [
            "Ticker", "Status", "Close", "Pivot_15D", "Pivot_Gap(%)",
            "VCP_Low", "Box_10D(%)", "Vol_5D_Ratio(%)", "RS_Rank",
        ]
        print("\n[미너비니 정밀 VCP TOP 10]")
        print(top10_df[view_cols].to_string(index=False))
    else:
        print("\n오늘 트렌드 템플릿 및 저점 지지 조건을 충족한 종목이 없습니다.")


if __name__ == "__main__":
    main()
