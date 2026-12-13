import os
from io import StringIO
import requests
import pandas as pd
import yfinance as yf

# 엔벨로프 편차율(10% / 15%) 산출용 고변동성 섹터 (이격도 기준선은 추천 필터 제외·참고용)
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

TARGET_COUNT = 5
SMALL_MID_N = 500
CHUNK_SIZE = 100
OUTPUT_DIR = "data_disparity"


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
    print(f"통합 스캔 대상 로드 완료: S&P 500 ({len(sp500)}개) + 중소형 상위 ({len(sm_combined)}개) = 총 {len(full_df)}개")
    return full_df


def analyze_stock(row, t_df: pd.DataFrame, latest_date: str) -> dict | None:
    if len(t_df) < 35:
        return None

    close = t_df["Close"]
    ma5 = close.rolling(window=5).mean()
    ma20 = close.rolling(window=20).mean()
    disp20 = (close / ma20) * 100.0

    # 볼린저밴드 (20, 2.0) 보조 확인
    bb_sd = close.rolling(window=20).std(ddof=0)
    bb_lower = ma20 - 2.0 * bb_sd

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    hist = macd_line - signal_line

    if pd.isna(disp20.iloc[-2]) or pd.isna(ma5.iloc[-1]) or pd.isna(ma20.iloc[-2]) or pd.isna(bb_lower.iloc[-1]):
        return None

    ticker = row.Ticker
    sector = row.Sector
    universe = row.Universe

    # 추천 비율: S&P 500 일반 10%(이격도 90) / 고변동성 15%(이격도 85), 중소형 15%(이격도 85)
    if universe == "S&P 500":
        sp_high_vol = {"Information Technology", "Communication Services", "Consumer Discretionary"}
        ref_threshold = 85.0 if sector in sp_high_vol else 90.0
    else:
        ref_threshold = 85.0 if sector in HIGH_VOL_SECTORS else 90.0

    env_dev = 1.0 - (ref_threshold / 100.0)
    lower_band = ma20 * env_dev
    prev_lower = float(lower_band.iloc[-2])
    curr_lower = float(lower_band.iloc[-1])
    curr_bb_lower = float(bb_lower.iloc[-1])

    o = float(t_df["Open"].iloc[-1])
    h = float(t_df["High"].iloc[-1])
    l = float(t_df["Low"].iloc[-1])
    c = float(close.iloc[-1])
    prev_l = float(t_df["Low"].iloc[-2])
    prev_c = float(close.iloc[-2])

    # 1단계: 엔벨로프 하단선 터치/이탈 및 재진입
    touched_prev = prev_l <= prev_lower
    touched_or_below = touched_prev or (l <= curr_lower) or (c <= curr_lower)
    env_reentry = touched_prev and (c > curr_lower)
    bb_below = (l <= curr_bb_lower) or (c <= curr_bb_lower)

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

    all_ok = env_reentry and macd_shrinking and candle_ok

    buy1 = round(c, 2)
    buy2 = round(c * 0.95, 2)
    buy3 = round(c * 0.90, 2)
    full_avg = 1.0 / (0.50 / c + 0.25 / (c * 0.95) + 0.25 / (c * 0.90))
    stop_loss = round(full_avg * 0.90, 2)
    ma20_val = float(ma20.iloc[-1])
    ma5_val = float(ma5.iloc[-1])
    tp1 = round(max(ma20_val, c * 1.02), 2)
    change_pct = round(((c - prev_c) / prev_c) * 100, 2)
    disp_curr = round(float(disp20.iloc[-1]), 2)
    gap_vs_lower = round(((c - curr_lower) / curr_lower) * 100, 2)

    is_sp_top10 = ticker in SP500_TOP10_SET
    is_sm_top10 = ticker in MIDSMALL_TOP10_SET
    is_core = is_sp_top10 or is_sm_top10

    if is_sp_top10:
        priority_label = "★S&P핵심TOP10"
    elif is_sm_top10:
        priority_label = "★중소형TOP10"
    else:
        priority_label = "일반"

    if all_ok:
        status = "매수 후보 (하단선 재진입+MACD+캔들)"
        rank_score = 0
    elif env_reentry and macd_shrinking:
        status = "대기 (하단선 재진입+MACD · 캔들 대기)"
        rank_score = 1
    elif env_reentry:
        status = "대기 (하단선 재진입 · MACD/캔들 대기)"
        rank_score = 2
    elif touched_or_below:
        status = "관찰 (하단선 터치/이탈 · 재진입 대기)"
        rank_score = 3
    else:
        status = "밴드 내 추세 (하단선 미도달)"
        rank_score = 4

    return {
        "Date": latest_date,
        "Universe": universe,
        "Ticker": ticker,
        "Name": row.Name,
        "Sector": sector,
        "Priority": priority_label,
        "Is_Core": is_core,
        "All_OK": all_ok,
        "Touched_Or_Below": touched_or_below,
        "Rank_Score": rank_score,
        "Env_Reentry": env_reentry,
        "BB_Below": bb_below,
        "MACD_Shrinking": macd_shrinking,
        "Candle_OK": candle_ok,
        "Status": status,
        "Close(1차_50%)": buy1,
        "2차매수(-5%_25%)": buy2,
        "3차매수(-10%_25%)": buy3,
        "전량손절(총시드-10%)": stop_loss,
        "1차익절(20일선/+2%↑)": tp1,
        "5일선(잔여추세)": round(ma5_val, 2),
        "BB_Lower": round(curr_bb_lower, 2),
        "Env_Lower": round(curr_lower, 2),
        "Gap_vs_Lower(%)": gap_vs_lower,
        "Change(%)": change_pct,
        "Disp20_Ref": disp_curr,
        "Disp20_Ref_Limit": ref_threshold,
        "MACD_Hist": round(hist_curr, 4),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    universe_df = get_combined_universe()
    total_stocks = len(universe_df)

    confirmed_all = []
    band_touch_records = []
    latest_date = pd.Timestamp.utcnow().strftime("%Y-%m-%d")

    for start in range(0, total_stocks, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, total_stocks)
        chunk_df = universe_df.iloc[start:end]
        tickers = chunk_df["Ticker"].tolist()
        print(f"데이터 수집 및 분석 중: {start + 1} ~ {end}번")

        try:
            data = yf.download(
                tickers,
                period="90d",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except Exception as e:
            print(f"청크 다운로드 오류 건너뜀: {e}")
            continue

        if data is None or data.empty:
            continue

        latest_date = data.index.max().strftime("%Y-%m-%d")
        is_multi = isinstance(data.columns, pd.MultiIndex)

        for row in chunk_df.itertuples(index=False):
            ticker = row.Ticker
            try:
                if is_multi:
                    if ticker not in data["Close"].columns:
                        continue
                    t_df = pd.DataFrame({
                        "Open": data["Open"][ticker],
                        "High": data["High"][ticker],
                        "Low": data["Low"][ticker],
                        "Close": data["Close"][ticker],
                    }).dropna()
                else:
                    t_df = data[["Open", "High", "Low", "Close"]].dropna()
            except Exception:
                continue

            rec = analyze_stock(row, t_df, latest_date)
            if not rec:
                continue

            if rec["All_OK"]:
                confirmed_all.append(rec)
            # 실제 하단선 터치·이탈·재진입 이력이 있는 종목만 후보 풀에 포함
            if rec["Touched_Or_Below"]:
                band_touch_records.append(rec)

    csv_cols = [
        "Date", "Universe", "Ticker", "Name", "Sector", "Priority", "Status",
        "Env_Reentry", "BB_Below", "MACD_Shrinking", "Candle_OK",
        "Close(1차_50%)", "2차매수(-5%_25%)", "3차매수(-10%_25%)",
        "전량손절(총시드-10%)", "1차익절(20일선/+2%↑)", "5일선(잔여추세)",
        "BB_Lower", "Env_Lower", "Gap_vs_Lower(%)", "Change(%)",
        "Disp20_Ref", "Disp20_Ref_Limit", "MACD_Hist",
    ]

    lines = [
        f"=== [S&P 500 + 중소형 상위 500] {latest_date} 오늘의 추천 리포트 ===",
        f"대상: S&P 500 (500개) + 미국 중소형주 상위 500위 = 총 {total_stocks}개 기업 전수 스캔",
        "조건: 엔벨로프(20, 10%/15%) 하단선 재진입 → MACD 음수 축소 + 하락 멈춤 캔들 (BB 20,2 병기)",
        "비중/손절: 비대칭 3분할(50:25:25) / 총 시드 -10% 손절 / 20일선(+2%↑) 절반익절 + 5일선 홀딩",
        "",
    ]

    if confirmed_all:
        confirmed_sorted = sorted(
            confirmed_all,
            key=lambda x: (not x["Is_Core"], x["Gap_vs_Lower(%)"], x["Universe"] != "S&P 500"),
        )
        final_picks = confirmed_sorted[:TARGET_COUNT]
        out_df = pd.DataFrame(final_picks)[csv_cols]

        lines.append(
            f"[통합 스캔 결과: 총 {len(confirmed_all)}개 조건 충족 → 최우선 {len(final_picks)}종목 선별]"
        )
        lines.append("")
        for idx, item in enumerate(final_picks, 1):
            lines.append(
                f"{idx}. {item['Ticker']} ({item['Name']}) | [{item['Universe']}] · [{item['Priority']}]\n"
                f"   · 종가/1차(50%): ${item['Close(1차_50%)']} | 2차(-5%, 25%): ${item['2차매수(-5%_25%)']} | 3차(-10%, 25%): ${item['3차매수(-10%_25%)']}\n"
                f"   · 전량손절(총시드-10%): ${item['전량손절(총시드-10%)']} | 1차익절(20일선/+2%↑): ${item['1차익절(20일선/+2%↑)']} | 5일선: ${item['5일선(잔여추세)']}\n"
                f"   · Env하단: ${item['Env_Lower']} ({item['Gap_vs_Lower(%)']:+.2f}%) | BB하단: ${item['BB_Lower']} | [참고] 20일 이격도: {item['Disp20_Ref']}%"
            )
    elif band_touch_records:
        fallback_list = sorted(
            band_touch_records,
            key=lambda x: (x["Rank_Score"], x["Gap_vs_Lower(%)"], not x["Is_Core"]),
        )[:TARGET_COUNT]
        out_df = pd.DataFrame(fallback_list)[csv_cols]

        lines.append("[통합 스캔 결과: 3단계 전 조건 충족 종목 0개 → 실제 하단선 터치/이탈·재진입 관찰 후보]")
        lines.append("")
        for idx, item in enumerate(fallback_list, 1):
            lines.append(
                f"{idx}. {item['Ticker']} ({item['Name']}) | [{item['Universe']}] · [{item['Priority']}] | {item['Status']}\n"
                f"   · 현재가: ${item['Close(1차_50%)']} ({item['Change(%)']:+.2f}%) | Env하단: ${item['Env_Lower']} ({item['Gap_vs_Lower(%)']:+.2f}%) | BB하단: ${item['BB_Lower']} | [참고] 이격도: {item['Disp20_Ref']}%"
            )
    else:
        out_df = pd.DataFrame(columns=csv_cols)
        lines.append("[통합 스캔 결과: 엔벨로프 하단선 이탈·재진입 종목이 0개입니다 (전 종목 관망)]")

    out_df.to_csv(f"{OUTPUT_DIR}/latest_candidates.csv", index=False, encoding="utf-8-sig")

    summary_text = "\n".join(lines)
    with open(f"{OUTPUT_DIR}/daily_report_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(summary_text)


if __name__ == "__main__":
    main()
