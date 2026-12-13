import os
from io import StringIO
import requests
import pandas as pd
import yfinance as yf

MA_WINDOW = 20
BB_STD = 2.0

# 섹터별 고변동성 기준
SP500_HIGH_VOL_SECTORS = {
    "Information Technology",
    "Communication Services",
    "Consumer Discretionary",
}
MIDSMALL_HIGH_VOL_SECTORS = {
    "Information Technology",
    "Communication Services",
    "Consumer Discretionary",
    "Health Care",
}

# 추천 엔벨로프 편차율 (이격도 환산: 10%→90, 12%→88, 15%→85)
SP500_ENV_NORMAL = 0.10
SP500_ENV_HIGH_VOL = 0.15
MIDSMALL_ENV_NORMAL = 0.12
MIDSMALL_ENV_HIGH_VOL = 0.15

# 15년 백테스트 검증 핵심 TOP 10
SP500_TOP10 = ["NRG", "TSLA", "DLTR", "VRT", "MRNA", "FANG", "EL", "OXY", "INCY", "UBER"]
MIDSMALL_TOP10 = ["ADMA", "RGLD", "GME", "CG", "THC", "ARLO", "MP", "AESI", "CALX", "RRC"]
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


def get_env_dev(universe: str, sector: str) -> float:
    if universe == "S&P 500":
        return SP500_ENV_HIGH_VOL if sector in SP500_HIGH_VOL_SECTORS else SP500_ENV_NORMAL
    return MIDSMALL_ENV_HIGH_VOL if sector in MIDSMALL_HIGH_VOL_SECTORS else MIDSMALL_ENV_NORMAL


def analyze_stock(row, t_df: pd.DataFrame, latest_date: str) -> dict | None:
    if len(t_df) < 35:
        return None

    close = t_df["Close"]
    ma5 = close.rolling(window=5).mean()
    ma20 = close.rolling(window=MA_WINDOW).mean()
    std20 = close.rolling(window=MA_WINDOW).std(ddof=0)
    bb_lower = ma20 - BB_STD * std20

    env_dev = get_env_dev(row.Universe, row.Sector)
    env_lower = ma20 * (1.0 - env_dev)
    disp20 = (close / ma20) * 100.0
    threshold = round((1.0 - env_dev) * 100.0, 1)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    hist = macd_line - macd_line.ewm(span=9, adjust=False).mean()

    if pd.isna(bb_lower.iloc[-2]) or pd.isna(env_lower.iloc[-2]) or pd.isna(ma5.iloc[-1]):
        return None

    o = float(t_df["Open"].iloc[-1])
    h = float(t_df["High"].iloc[-1])
    l = float(t_df["Low"].iloc[-1])
    c = float(close.iloc[-1])
    prev_l = float(t_df["Low"].iloc[-2])
    prev_c = float(close.iloc[-2])

    curr_bb_l, prev_bb_l = float(bb_lower.iloc[-1]), float(bb_lower.iloc[-2])
    curr_env_l, prev_env_l = float(env_lower.iloc[-1]), float(env_lower.iloc[-2])

    # 조건 ①: BB(20,2) + 엔벨로프(20, 10~15%) 동시 이탈 후 재진입
    both_touched_prev = (prev_l <= prev_bb_l) and (prev_l <= prev_env_l)
    both_break_now = (c < curr_bb_l) and (c < curr_env_l)
    env_reentry = both_touched_prev and (c > curr_env_l) and (c >= curr_bb_l)

    # 조건 ②: MACD 음수 히스토그램 축소
    hist_curr = float(hist.iloc[-1])
    hist_prev = float(hist.iloc[-2])
    macd_shrinking = (hist_curr < 0) and (hist_curr > hist_prev)

    # 조건 ③: 하락 멈춤 캔들
    candle_range = h - l
    lower_wick = min(o, c) - l
    body = abs(c - o)
    is_long_lower_wick = candle_range > 0 and (lower_wick / candle_range) >= 0.35 and lower_wick >= body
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
    gap_vs_lower = round(((c - curr_env_l) / curr_env_l) * 100, 2)

    is_sp_top10 = row.Ticker in SP500_TOP10_SET
    is_sm_top10 = row.Ticker in MIDSMALL_TOP10_SET
    is_core = is_sp_top10 or is_sm_top10
    priority_label = "★S&P핵심TOP10" if is_sp_top10 else ("★중소형TOP10" if is_sm_top10 else "일반")

    if all_ok:
        status = "매수 후보 (BB+엔벨 재진입+MACD+캔들)"
        priority_rank = 0
    elif env_reentry and macd_shrinking:
        status = "대기 (BB+엔벨 재진입+MACD · 캔들 대기)"
        priority_rank = 1
    elif env_reentry:
        status = "대기 (BB+엔벨 재진입 · MACD/캔들 대기)"
        priority_rank = 2
    elif both_break_now or both_touched_prev:
        status = "관찰 (BB+엔벨 동시 이탈 · 재진입 대기)"
        priority_rank = 3
    else:
        status = "밴드 내 추세 (미이탈)"
        priority_rank = 4

    return {
        "Date": latest_date,
        "Universe": row.Universe,
        "Ticker": row.Ticker,
        "Name": row.Name,
        "Sector": row.Sector,
        "Priority": priority_label,
        "Is_Core": is_core,
        "Priority_Rank": priority_rank,
        "All_OK": all_ok,
        "Both_Break_Now": both_break_now,
        "Env_Reentry": env_reentry,
        "MACD_Shrinking": macd_shrinking,
        "Candle_OK": candle_ok,
        "Status": status,
        "Close(1차_50%)": buy1,
        "2차매수(-5%_25%)": buy2,
        "3차매수(-10%_25%)": buy3,
        "전량손절(총시드-10%)": stop_loss,
        "1차익절(20일선/+2%↑)": tp1,
        "5일선(잔여추세)": round(ma5_val, 2),
        "BB_Lower": round(curr_bb_l, 2),
        "Env_Lower": round(curr_env_l, 2),
        "Env_Pct(%)": int(env_dev * 100),
        "Gap_vs_Lower(%)": gap_vs_lower,
        "Change(%)": change_pct,
        "Disp20": disp_curr,
        "Disp20_Limit": threshold,
        "Disp_Gap": round(disp_curr - threshold, 2),
        "MACD_Hist": round(hist_curr, 4),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    universe_df = get_combined_universe()
    total_stocks = len(universe_df)

    confirmed_all = []
    breakout_watch = []
    core_records = {}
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
            elif rec["Priority_Rank"] <= 3:
                breakout_watch.append(rec)
            if rec["Is_Core"]:
                core_records[ticker] = rec

    csv_cols = [
        "Date", "Universe", "Ticker", "Name", "Sector", "Priority", "Status",
        "Env_Reentry", "Both_Break_Now", "MACD_Shrinking", "Candle_OK",
        "Close(1차_50%)", "2차매수(-5%_25%)", "3차매수(-10%_25%)",
        "전량손절(총시드-10%)", "1차익절(20일선/+2%↑)", "5일선(잔여추세)",
        "BB_Lower", "Env_Lower", "Env_Pct(%)", "Change(%)",
        "Disp20", "Disp20_Limit", "MACD_Hist",
    ]

    lines = [
        f"=== [S&P 500 + 중소형 상위 500] {latest_date} 오늘의 추천 리포트 ===",
        f"대상: 총 {total_stocks}개 기업 전수 스캔",
        "지표: BB(20, 2.0) + 엔벨로프(S&P 10%/15%, 중소형 12%/15%) 동시 이탈 후 재진입 + MACD 음수 축소 + 멈춤 캔들",
        "비중/손절: 50:25:25 분할 / 총 시드 -10% 손절 / 20일선(+2%↑) 절반익절 + 5일선 추세 대응",
        "",
    ]

    if confirmed_all:
        confirmed_sorted = sorted(
            confirmed_all,
            key=lambda x: (not x["Is_Core"], x["Disp_Gap"], x["Universe"] != "S&P 500"),
        )
        final_picks = confirmed_sorted[:TARGET_COUNT]
        out_df = pd.DataFrame(final_picks)[csv_cols]
        lines.append(f"[정식 매수 후보: 총 {len(confirmed_all)}개 중 최우선 {len(final_picks)}종목]")
        lines.append("")
        for idx, item in enumerate(final_picks, 1):
            lines.append(
                f"{idx}. {item['Ticker']} ({item['Name']}) | [{item['Universe']}] · [{item['Priority']}]\n"
                f"   · 1차(50%): ${item['Close(1차_50%)']} | 2차(-5%): ${item['2차매수(-5%_25%)']} | 3차(-10%): ${item['3차매수(-10%_25%)']}\n"
                f"   · 손절(-10%): ${item['전량손절(총시드-10%)']} | 1차익절: ${item['1차익절(20일선/+2%↑)']} | 5일선: ${item['5일선(잔여추세)']}\n"
                f"   · BB하단: ${item['BB_Lower']} | 엔벨({item['Env_Pct(%)']}%)하단: ${item['Env_Lower']} | 참고 이격도: {item['Disp20']}"
            )
    elif breakout_watch:
        watch_sorted = sorted(breakout_watch, key=lambda x: (x["Priority_Rank"], x["Gap_vs_Lower(%)"]))[:10]
        out_df = pd.DataFrame(watch_sorted)[csv_cols]
        lines.append("[정식 매수 후보 0개 → BB+엔벨로프 동시 이탈/재진입 대기 관찰 TOP 10]")
        lines.append("")
        for idx, item in enumerate(watch_sorted, 1):
            lines.append(
                f"{idx}. {item['Ticker']} ({item['Name']}) | [{item['Universe']}] | {item['Status']}\n"
                f"   · 현재가: ${item['Close(1차_50%)']} ({item['Change(%)']}%) | BB하단: ${item['BB_Lower']} | 엔벨({item['Env_Pct(%)']}%): ${item['Env_Lower']} | 이격도: {item['Disp20']}"
            )
    else:
        core_list = sorted(core_records.values(), key=lambda x: x["Disp_Gap"])
        out_df = pd.DataFrame(core_list)[csv_cols] if core_list else pd.DataFrame(columns=csv_cols)
        lines.append("[정식 매수 후보 및 BB+엔벨로프 동시 이탈 종목 0개 — 전 종목 관망]")
        lines.append("→ 참고: 핵심 TOP 20 현황 (과매도 근접 순)")
        lines.append("")
        for idx, item in enumerate(core_list, 1):
            lines.append(
                f"{idx}. {item['Ticker']} ({item['Name']}) | [{item['Universe']}] | {item['Status']}\n"
                f"   · 현재가: ${item['Close(1차_50%)']} ({item['Change(%)']}%) | 참고 이격도: {item['Disp20']} (기준 {item['Disp20_Limit']}) | MACD: {item['MACD_Hist']}"
            )

    out_df.to_csv(f"{OUTPUT_DIR}/latest_candidates.csv", index=False, encoding="utf-8-sig")
    summary_text = "\n".join(lines)
    with open(f"{OUTPUT_DIR}/daily_report_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)
    print(summary_text)


if __name__ == "__main__":
    main()
