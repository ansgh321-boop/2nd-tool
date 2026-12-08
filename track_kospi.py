import os
import pandas as pd
import yfinance as yf
import FinanceDataReader as fdr

MA_WINDOW = 25              # 25일 이동평균선
MIN_AVG_VALUE_EOK = 10.0    # 최소 20일 평균 거래대금 기준 (단위: 억 원)
TARGET_COUNT = 10           # 항상 추려서 발송할 상위 종목 수
CHUNK_SIZE = 50
OUTPUT_DIR = "data_kospi"

# 변동성 큰 업종 키워드 → 25일 이격도 80 이하 적용 (그 외 업종은 85 이하)
HIGH_VOL_KEYWORDS = [
    "반도체", "전기전자", "전자", "소프트웨어", "인터넷", "게임", "엔터", "미디어",
    "의약품", "제약", "바이오", "헬스케어", "의료", "2차전지", "배터리", "화학",
    "IT", "통신장비", "로봇", "방산", "우주", "항공", "신재생", "태양광",
]


def get_kospi_all_universe() -> pd.DataFrame:
    """코스피 보통주 전 종목 목록과 업종(Sector)을 불러옵니다."""
    krx = fdr.StockListing("KOSPI")
    krx["Code"] = krx["Code"].astype(str).str.zfill(6)

    # 우선주/스팩 제외 (보통주는 보통 코드가 '0'으로 끝남)
    krx = krx[krx["Code"].str.endswith("0")].copy()

    if "Marcap" in krx.columns:
        krx = krx.sort_values(by="Marcap", ascending=False)

    # 업종(Sector) 정보 보강 (KRX-DESC에 상세 업종 포함)
    sector_map = {}
    try:
        desc = fdr.StockListing("KRX-DESC")
        if "Code" in desc.columns and "Sector" in desc.columns:
            desc["Code"] = desc["Code"].astype(str).str.zfill(6)
            sector_map = dict(zip(desc["Code"], desc["Sector"].fillna("기타")))
    except Exception:
        pass

    fallback_col = "Sector" if "Sector" in krx.columns else ("Dept" if "Dept" in krx.columns else None)
    sectors = []
    for row in krx.itertuples(index=False):
        sec = sector_map.get(row.Code, "")
        if not sec and fallback_col:
            sec = getattr(row, fallback_col, "기타")
        sectors.append(str(sec).strip() if pd.notna(sec) and str(sec).strip() else "기타")

    result = pd.DataFrame({
        "Code": krx["Code"].values,
        "Ticker": (krx["Code"] + ".KS").values,
        "Name": krx["Name"].astype(str).str.strip().values,
        "Sector": sectors,
    }).reset_index(drop=True)

    print(f"코스피 보통주 전 종목 스캔 대상 로드 완료: 총 {len(result)}개")
    return result


def get_threshold(sector: str, name: str) -> float:
    text = f"{sector} {name}"
    if any(kw in text for kw in HIGH_VOL_KEYWORDS):
        return 80.0
    return 85.0


def analyze_stock(row, t_df: pd.DataFrame, latest_date: str) -> dict | None:
    if len(t_df) < 40:
        return None

    close = t_df["Close"]
    volume = t_df["Volume"]

    # 거래대금 필터: 최근 20거래일 평균 거래대금(억 원)
    trading_value_eok = (close * volume) / 1e8
    avg_value_20d = float(trading_value_eok.rolling(window=20).mean().iloc[-1])
    if pd.isna(avg_value_20d) or avg_value_20d < MIN_AVG_VALUE_EOK:
        return None

    ma5 = close.rolling(window=5).mean()
    ma25 = close.rolling(window=MA_WINDOW).mean()
    disp25 = (close / ma25) * 100

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    hist = macd_line - signal_line

    if pd.isna(disp25.iloc[-2]) or pd.isna(ma5.iloc[-1]):
        return None

    threshold = get_threshold(row.Sector, row.Name)

    # 조건 ①: 25일 이격도 2거래일 연속 과매도 (고변동성 80 / 일반 85)
    oversold_2d = (
        disp25.iloc[-2] <= threshold
        and disp25.iloc[-1] <= threshold
    )

    # 조건 ②: MACD 음수 히스토그램 축소
    hist_curr = float(hist.iloc[-1])
    hist_prev = float(hist.iloc[-2])
    macd_shrinking = (hist_curr < 0) and (hist_curr > hist_prev)

    # 조건 ③: 하락 멈춤 캔들
    o = float(t_df["Open"].iloc[-1])
    h = float(t_df["High"].iloc[-1])
    l = float(t_df["Low"].iloc[-1])
    c = float(close.iloc[-1])
    prev_l = float(t_df["Low"].iloc[-2])
    prev_c = float(t_df["Close"].iloc[-2])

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

    all_ok = oversold_2d and macd_shrinking and candle_ok

    buy1 = int(round(c))
    buy2 = int(round(c * 0.95))
    buy3 = int(round(c * 0.90))
    full_avg = 1.0 / (0.50 / c + 0.25 / (c * 0.95) + 0.25 / (c * 0.90))
    stop_loss = int(round(full_avg * 0.90))
    ma25_val = float(ma25.iloc[-1])
    ma5_val = float(ma5.iloc[-1])
    tp1 = int(round(max(ma25_val, c * 1.02)))
    change_pct = round(((c - prev_c) / prev_c) * 100, 2)
    disp_curr = round(float(disp25.iloc[-1]), 2)

    if all_ok:
        status = "매수 후보 (전 조건 충족)"
        priority_rank = 0
    elif oversold_2d and macd_shrinking:
        status = "대기 (2일 과매도 + MACD 축소, 캔들 대기)"
        priority_rank = 1
    elif oversold_2d:
        status = "관찰 (2일 과매도 유지 중)"
        priority_rank = 2
    elif disp_curr <= threshold:
        status = f"초기 과매도 (이격도 {threshold} 이하 진입)"
        priority_rank = 3
    else:
        status = "과매도 근접"
        priority_rank = 4

    return {
        "Date": latest_date,
        "Code": row.Code,
        "Name": row.Name,
        "Sector": row.Sector,
        "Priority_Rank": priority_rank,
        "All_OK": all_ok,
        "Status": status,
        "Close(1차_50%)": buy1,
        "2차매수(-5%_25%)": buy2,
        "3차매수(-10%_25%)": buy3,
        "전량손절(총시드-10%)": stop_loss,
        "1차익절(25일선/+2%↑)": tp1,
        "5일선(잔여추세)": int(round(ma5_val)),
        "Change(%)": change_pct,
        "Disp25": disp_curr,
        "Disp25_Limit": threshold,
        "Disp_Gap": round(disp_curr - threshold, 2),
        "MACD_Hist": round(hist_curr, 2),
        "20일평균거래대금(억)": round(avg_value_20d, 1),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    universe_df = get_kospi_all_universe()
    total_stocks = len(universe_df)

    all_records = []
    latest_date = pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d")

    for start in range(0, total_stocks, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, total_stocks)
        chunk_df = universe_df.iloc[start:end]
        tickers = chunk_df["Ticker"].tolist()
        print(f"코스피 전 종목 데이터 분석 중: {start + 1} ~ {end}번")

        try:
            data = yf.download(
                tickers,
                period="4mo",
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
                        "Volume": data["Volume"][ticker],
                    }).dropna()
                else:
                    t_df = data[["Open", "High", "Low", "Close", "Volume"]].dropna()
            except Exception:
                continue

            rec = analyze_stock(row, t_df, latest_date)
            if rec:
                all_records.append(rec)

    csv_cols = [
        "Date", "Code", "Name", "Sector", "Status",
        "Close(1차_50%)", "2차매수(-5%_25%)", "3차매수(-10%_25%)",
        "전량손절(총시드-10%)", "1차익절(25일선/+2%↑)", "5일선(잔여추세)",
        "Change(%)", "Disp25", "Disp25_Limit", "MACD_Hist", "20일평균거래대금(억)",
    ]

    # 우선순위(전조건충족 → 대기 → 관찰 → 초기과매도 → 근접) 및 이격도 깊은 순으로 상위 10개 추출
    sorted_all = sorted(all_records, key=lambda x: (x["Priority_Rank"], x["Disp_Gap"]))
    final_picks = sorted_all[:TARGET_COUNT]
    confirmed_cnt = sum(1 for x in all_records if x["All_OK"])

    lines = [
        f"=== [코스피 전 종목 ({total_stocks}개 중 거래대금 {MIN_AVG_VALUE_EOK:.0f}억↑ {len(all_records)}개)] {latest_date} 25일 이격도 TOP {TARGET_COUNT} ===",
        f"조건: 25일 이격도 고변동성 80 / 일반 85 이하 2일 연속 + MACD 음수 축소 + 하락 멈춤 캔들 (20일 평균 거래대금 {MIN_AVG_VALUE_EOK:.0f}억↑)",
        "비중/손절: 비대칭 3분할(50:25:25) / 총 시드 -10% 손절 / 25일선(+2%↑) 절반익절 + 5일선 홀딩",
        f"[스캔 결과: 전 조건 충족 {confirmed_cnt}개 / 우선순위 순 상위 {len(final_picks)}종목 선별]",
        "",
    ]

    for idx, item in enumerate(final_picks, 1):
        lines.append(
            f"{idx}. {item['Name']} ({item['Code']}) | [{item['Sector']}] | {item['Status']}\n"
            f"   · 현재가/1차(50%): {item['Close(1차_50%)']:,}원 ({item['Change(%)']}%) | 2차(-5%): {item['2차매수(-5%_25%)']:,}원 | 3차(-10%): {item['3차매수(-10%_25%)']:,}원\n"
            f"   · 손절: {item['전량손절(총시드-10%)']:,}원 | 1차익절(25일선): {item['1차익절(25일선/+2%↑)']:,}원 | 5일선: {item['5일선(잔여추세)']:,}원\n"
            f"   · 25일 이격도: {item['Disp25']}% (기준 {item['Disp25_Limit']}) | MACD: {item['MACD_Hist']} | 거래대금(20일평균): {item['20일평균거래대금(억)']}억"
        )

    out_df = pd.DataFrame(final_picks)[csv_cols] if final_picks else pd.DataFrame(columns=csv_cols)
    out_df.to_csv(f"{OUTPUT_DIR}/latest_candidates.csv", index=False, encoding="utf-8-sig")

    summary_text = "\n".join(lines)
    with open(f"{OUTPUT_DIR}/daily_report_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(summary_text)


if __name__ == "__main__":
    main()
