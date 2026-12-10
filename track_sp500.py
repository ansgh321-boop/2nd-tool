import os
from io import StringIO
import requests
import pandas as pd
import yfinance as yf

MA_WINDOW = 20
MA5_WINDOW = 5
TARGET_COUNT = 5
SMALL_MID_N = 500
CHUNK_SIZE = 100
OUTPUT_DIR = "data_disparity"

# 비대칭 3분할 비중 및 진입 배수
WEIGHTS = (0.50, 0.25, 0.25)
SPLIT_MULTS = (1.00, 0.95, 0.90)
STOP_LOSS_PCT = 0.10
FIRST_TP_MIN_GAIN = 1.02
MAX_HOLD_DAYS = 15

# 엔벨로프 편차율(1 - 기준/100) 및 참고용 이격도 기준선
HIGH_VOL_SECTORS = {
    "Information Technology",
    "Communication Services",
    "Consumer Discretionary",
    "Health Care",
}

SP500_TOP10 = [
    "NRG", "TSLA", "DLTR", "VRT", "MRNA",
    "FANG", "EL", "OXY", "INCY", "UBER",
]

MIDSMALL_TOP10 = [
    "ADMA", "RGLD", "GME", "CG", "THC",
    "ARLO", "MP", "AESI", "CALX", "RRC",
]

SP500_TOP10_SET = set(SP500_TOP10)
MIDSMALL_TOP10_SET = set(MIDSMALL_TOP10)


def fetch_wiki_table(url: str, min_rows: int) -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(StringIO(resp.text))
    for tbl in tables:
        sym_col = next((c for c in tbl.columns if "Symbol" in str(c) or "Ticker" in str(c)), None)
        sec_col = next((c for c in tbl.columns if "Security" in str(c) or "Company" in str(c)), None)
        gics_col = next((c for c in tbl.columns if "GICS Sector" in str(c) or "Sector" in str(c)), None)
        if sym_col and sec_col and gics_col and len(tbl) >= min_rows:
            return pd.DataFrame({
                "Ticker": tbl[sym_col].astype(str).str.strip().str.replace(".", "-", regex=False),
                "Name": tbl[sec_col].astype(str).str.strip(),
                "Sector": tbl[gics_col].astype(str).str.strip(),
            })
    raise ValueError(f"테이블 추출 실패: {url}")


def get_combined_universe() -> pd.DataFrame:
    sp500 = fetch_wiki_table("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", 450)
    sp500["Universe"] = "S&P 500"

    sp400 = fetch_wiki_table("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies", 350)
    sp600 = fetch_wiki_table("https://en.wikipedia.org/wiki/List_of_S%26P_600_companies", 500)

    sm_combined = pd.concat([sp400, sp600], ignore_index=True).drop_duplicates(subset=["Ticker"])
    sm_combined = sm_combined[~sm_combined["Ticker"].isin(set(sp500["Ticker"]))].head(SMALL_MID_N).copy()
    sm_combined["Universe"] = "러셀/중소형 TOP500"

    full_df = pd.concat([sp500, sm_combined], ignore_index=True).drop_duplicates(subset=["Ticker"]).reset_index(drop=True)
    print(
        f"통합 스캔 대상 로드 완료: S&P 500 ({len(sp500)}개) + "
        f"중소형 상위 ({len(sm_combined)}개) = 총 {len(full_df)}개"
    )
    return full_df


def calc_targets_and_weights(close_price: float, ma20_val: float) -> dict:
    p1 = close_price * SPLIT_MULTS[0]
    p2 = close_price * SPLIT_MULTS[1]
    p3 = close_price * SPLIT_MULTS[2]

    avg_price = 1.0 / (
        WEIGHTS[0] / p1 + WEIGHTS[1] / p2 + WEIGHTS[2] / p3
    )
    stop_loss = avg_price * (1.0 - STOP_LOSS_PCT)
    tp1 = max(ma20_val, close_price * FIRST_TP_MIN_GAIN)

    return {
        "Close(1차_50%)": round(p1, 2),
        "2차매수(-5%_25%)": round(p2, 2),
        "3차매수(-10%_25%)": round(p3, 2),
        "3분할평단": round(avg_price, 2),
        "전량손절(-10%)": round(stop_loss, 2),
        "1차익절(20일선/+2%↑)": round(tp1, 2),
        "비중_1차(%)": int(WEIGHTS[0] * 100),
        "비중_2차(%)": int(WEIGHTS[1] * 100),
        "비중_3차(%)": int(WEIGHTS[2] * 100),
        "최대보유일": MAX_HOLD_DAYS,
    }


def analyze_stock(row, t_df: pd.DataFrame, latest_date: str) -> dict | None:
    if len(t_df) < 35:
        return None

    close = t_df["Close"]
    ma5 = close.rolling(window=MA5_WINDOW).mean()
    ma20 = close.rolling(window=MA_WINDOW).mean()
    disp20 = (close / ma20) * 100

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    hist = macd_line - macd_line.ewm(span=9, adjust=False).mean()

    if pd.isna(disp20.iloc[-2]) or pd.isna(ma5.iloc[-1]) or pd.isna(ma20.iloc[-2]):
        return None

    ticker = row.Ticker
    sector = row.Sector
    universe = row.Universe

    if universe == "S&P 500":
        sp_high_vol = {"Information Technology", "Communication Services", "Consumer Discretionary"}
        ref_threshold = 85.0 if sector in sp_high_vol else 90.0
    else:
        ref_threshold = 85.0 if sector in HIGH_VOL_SECTORS else 90.0

    # 1단계: 엔벨로프 하단선 터치 후 재진입
    env_dev = 1.0 - (ref_threshold / 100.0)
    lower_band = ma20 * env_dev
    prev_lower = float(lower_band.iloc[-2])
    curr_lower = float(lower_band.iloc[-1])

    o = float(t_df["Open"].iloc[-1])
    h = float(t_df["High"].iloc[-1])
    l = float(t_df["Low"].iloc[-1])
    c = float(close.iloc[-1])
    prev_l = float(t_df["Low"].iloc[-2])
    prev_c = float(close.iloc[-2])

    touched_prev = prev_l <= prev_lower
    env_reentry = touched_prev and (c > curr_lower)

    # 2단계: MACD 음수 히스토그램 축소
    hist_curr = float(hist.iloc[-1])
    hist_prev = float(hist.iloc[-2])
    macd_shrinking = (hist_curr < 0) and (hist_curr > hist_prev)

    # 3단계: 하락 멈춤 캔들
    candle_range = h - l
    lower_wick = min(o, c) - l
    body = abs(c - o)
    is_long_lower_wick = (
        candle_range > 0
        and (lower_wick / candle_range) >= 0.35
        and lower_wick >= body
    )
    is_bullish_hold = (c > o) and (l >= prev_l * 0.995)
    candle_ok = is_long_lower_wick or is_bullish_hold

    # 이격도 과매도 기준선은 추천 필터에서 제외하고 참고용으로만 유지
    all_ok = env_reentry and macd_shrinking and candle_ok
    gap_vs_lower = round(((c - curr_lower) / curr_lower) * 100, 2)

    if all_ok:
        status = "매수 후보 (하단선 재진입+MACD+캔들)"
        rank_score = 0
    elif env_reentry and macd_shrinking:
        status = "대기 (하단선 재진입+MACD · 캔들 대기)"
        rank_score = 1
    elif env_reentry:
        status = "대기 (하단선 재진입 · MACD/캔들 대기)"
        rank_score = 2
    elif touched_prev or c <= curr_lower:
        status = "관찰 (하단선 터치/이탈 · 재진입 대기)"
        rank_score = 3
    elif macd_shrinking:
        status = "관찰 (MACD 음수 축소 · 하단선 대기)"
        rank_score = 4
    else:
        status = "밴드 내 추세 (참고용)"
        rank_score = 5

    is_sp_top10 = ticker in SP500_TOP10_SET
    is_sm_top10 = ticker in MIDSMALL_TOP10_SET
    is_core = is_sp_top10 or is_sm_top10

    if is_sp_top10:
        priority_label = "★S&P핵심TOP10"
    elif is_sm_top10:
        priority_label = "★중소형TOP10"
    else:
        priority_label = "일반"

    targets = calc_targets_and_weights(c, float(ma20.iloc[-1]))

    return {
        "Date": latest_date,
        "Universe": universe,
        "Ticker": ticker,
        "Name": row.Name,
        "Sector": sector,
        "Priority": priority_label,
        "Is_Core": is_core,
        "All_OK": all_ok,
        "Rank_Score": rank_score,
        "Env_Reentry": env_reentry,
        "MACD_Shrinking": macd_shrinking,
        "Candle_OK": candle_ok,
        "Status": status,
        **targets,
        "5일선(잔여추세)": round(float(ma5.iloc[-1]), 2),
        "Env_Lower": round(curr_lower, 2),
        "Gap_vs_Lower(%)": gap_vs_lower,
        "Change(%)": round(((c - prev_c) / prev_c) * 100, 2),
        "Disp20_Ref": round(float(disp20.iloc[-1]), 2),
        "Disp20_Ref_Limit": ref_threshold,
        "MACD_Hist": round(hist_curr, 4),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    universe_df = get_combined_universe()
    total_stocks = len(universe_df)

    confirmed_all = []
    all_records = []
    latest_date = pd.Timestamp.utcnow().strftime("%Y-%m-%d")

    for start in range(0, total_stocks, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, total_stocks)
        chunk_df = universe_df.iloc[start:end]
        tickers = chunk_df["Ticker"].tolist()
        print(f"데이터 수집 및 분석 중: {start + 1} ~ {end}번")

        try:
            data = yf.download(
                tickers, period="90d", interval="1d",
                auto_adjust=True, progress=False, threads=True,
            )
        except Exception as e:
            print(f"청크 다운로드 오류 건너뜀: {e}")
            continue

        if data is None or data.empty:
            continue

        latest_date = data.index.max
