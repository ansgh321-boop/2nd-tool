import os
import re
from io import StringIO
import requests
import pandas as pd
import yfinance as yf

MA_WINDOW = 25          # 25일 이동평균선
LOW_VALUE_EOK = 1.0     # 1그룹 기준: 20일 평균 거래대금 1억 원 이상
HIGH_VALUE_EOK = 10.0   # 2그룹 기준: 20일 평균 거래대금 10억 원 이상
TARGET_COUNT = 10       # 각 그룹별 추출 종목 수 (상위 10개)
CHUNK_SIZE = 50
OUTPUT_DIR = "data_kospi"

# 변동성 큰 업종 키워드 → 25일 이격도 80 이하 적용 (그 외 업종은 85 이하)
HIGH_VOL_KEYWORDS = [
    "반도체", "전기전자", "전자", "소프트웨어", "인터넷", "게임", "엔터", "미디어",
    "의약품", "제약", "바이오", "헬스케어", "의료", "2차전지", "배터리", "화학",
    "IT", "통신장비", "로봇", "방산", "우주", "항공", "신재생", "태양광",
    "하이닉스", "에코프로", "한미반도체", "셀트리온", "카카오", "NAVER", "크래프톤",
]

# 외부 목록 수집 실패 시 비상용 코스피 주요 보통주 백업 목록
FALLBACK_KOSPI_CODES = [
    ("005930", "삼성전자"), ("000660", "SK하이닉스"), ("373220", "LG에너지솔루션"),
    ("207940", "삼성바이오로직스"), ("005380", "현대차"), ("000270", "기아"),
    ("068270", "셀트리온"), ("035420", "NAVER"), ("035720", "카카오"),
    ("105560", "KB금융"), ("055550", "신한지주"), ("006400", "삼성SDI"),
    ("051910", "LG화학"), ("028260", "삼성물산"), ("012330", "현대모비스"),
    ("032830", "삼성생명"), ("086790", "하나금융지주"), ("000490", "대동"),
    ("006120", "SK디스커버리"), ("032350", "롯데관광개발"), ("003010", "혜인"),
    ("180640", "한진칼"), ("007810", "코리아써키트"), ("069260", "TKG휴켐스"),
    ("005430", "한국공항"), ("267850", "아시아나IDT"), ("069960", "현대백화점"),
]


def get_kospi_all_universe() -> pd.DataFrame:
    """KRX 로그인 없이 코스피 보통주 전 종목 목록을 불러옵니다 (실패 시 백업 목록 사용)."""
    headers = {"User-Agent": "Mozilla/5.0"}

    # 1차 시도: KRX KIND 상장법인 목록
    try:
        kind_url = "https://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13&marketType=stockMkt"
        resp = requests.get(kind_url, headers=headers, timeout=15)
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        if tables:
            df = tables[0].copy()
            code_col = next((c for c in df.columns if "종목코드" in str(c) or "코드" in str(c)), None)
            name_col = next((c for c in df.columns if "회사명" in str(c) or "종목명" in str(c)), None)
            if code_col and name_col:
                df["Code"] = df[code_col].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
                df["Name"] = df[name_col].astype(str).str.strip()
                df = df[df["Code"].str.endswith("0") & (~df["Name"].str.contains("스팩", na=False))].copy()
                df = df.drop_duplicates(subset=["Code"]).reset_index(drop=True)
                if not df.empty:
                    result = pd.DataFrame({
                        "Code": df["Code"].values,
                        "Ticker": (df["Code"] + ".KS").values,
                        "Name": df["Name"].values,
                        "Sector": ["기타"] * len(df),
                    })
                    print(f"KIND 코스피 보통주 로드 완료: 총 {len(result)}개")
                    return result
    except Exception as e:
        print(f"KIND 목록 조회 실패({e}), 네이버 금융 목록으로 전환합니다.")

    # 2차 시도: 네이버 금융 시가총액 페이지
    try:
        rows = []
        seen_codes = set()
        for page in range(1, 50):
            url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok=0&page={page}"
            resp = requests.get(url, headers=headers, timeout=15)
            resp.encoding = "euc-kr"
            matches = re.findall(r'href="/item/main\.naver\?code=(\d{6})"[^>]*>([^<]+)</a>', resp.text)
            if not matches:
                break
            added = 0
            for code, name in matches:
                name = name.strip()
                if not name or code in seen_codes:
                    continue
                seen_codes.add(code)
                added += 1
                if code.endswith("0") and "스팩" not in name:
                    rows.append({
                        "Code": code,
                        "Ticker": f"{code}.KS",
                        "Name": name,
                        "Sector": "기타",
                    })
            if added == 0:
                break
        if rows:
            result = pd.DataFrame(rows).drop_duplicates(subset=["Code"]).reset_index(drop=True)
            print(f"네이버 코스피 보통주 로드 완료: 총 {len(result)}개")
            return result
    except Exception as e:
        print(f"네이버 목록 조회 실패({e}), 백업 목록으로 전환합니다.")

    # 3차 백업: 기본 코스피 주요 종목
    result = pd.DataFrame([
        {"Code": c, "Ticker": f"{c}.KS", "Name": n, "Sector": "기타"}
        for c, n in FALLBACK_KOSPI_CODES
    ])
    print(f"백업 코스피 종목 로드 완료: 총 {len(result)}개")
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

    # 최근 20거래일 평균 거래대금(억 원)
    trading_value_eok = (close * volume) / 1e8
    avg_value_20d = float(trading_value_eok.rolling(window=20).mean().iloc[-1])
    if pd.isna(avg_value_20d):
        avg_value_20d = 0.0

    ma5 = close.rolling(window=5).mean()
    ma25 = close.rolling(window=MA_WINDOW).mean()
    disp25 = (close / ma25) * 100

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    hist = macd_line - signal_line

    if pd.isna(disp25.iloc[-2]) or pd.isna(ma5.iloc[-1]) or pd.isna(ma25.iloc[-2]):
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
    prev_c = float(close.iloc[-2])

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

    # 조건 ④: 엔벨로프 하단선 터치 후 재진입
    env_dev = 1.0 - (threshold / 100.0)
    lower_band = ma25 * env_dev
    prev_lower = float(lower_band.iloc[-2])
    curr_lower = float(lower_band.iloc[-1])
    env_reentry = (prev_l <= prev_lower) and (c > curr_lower)

    all_ok = oversold_2d and macd_shrinking and candle_ok and env_reentry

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
        status = "매수 후보 (전 조건+엔벨로프 재진입)"
        priority_rank = 0
    elif oversold_2d and macd_shrinking and env_reentry:
        status = "대기 (엔벨로프 재진입 · 캔들 대기)"
        priority_rank = 1
    elif oversold_2d and macd_shrinking:
        status = "대기 (2일 과매도+MACD · 하단선/캔들 대기)"
        priority_rank = 2
    elif oversold_2d:
        status = "관찰 (2일 과매도)"
        priority_rank = 3
    elif disp_curr <= threshold:
        status = f"초기 과매도 ({threshold}↓)"
        priority_rank = 4
    else:
        status = "과매도 근접"
        priority_rank = 5

    return {
        "Date": latest_date,
        "Code": row.Code,
        "Name": row.Name,
        "Sector": row.Sector,
        "Priority_Rank": priority_rank,
        "All_OK": all_ok,
        "Env_Reentry": env_reentry,
        "Env_Lower": int(round(curr_lower)),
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


def pick_top10_with_fallback(records: list[dict], target_n: int = TARGET_COUNT) -> list[dict]:
    """우선순위 및 이격도 깊은 순으로 상위 10개 추출"""
    return sorted(records, key=lambda x: (x["Priority_Rank"], x["Disp_Gap"]))[:target_n]


def format_section(title: str, items: list[dict]) -> list[str]:
    sec_lines = [title]
    for idx, item in enumerate(items, 1):
        sec_lines.append(
            f"{idx}. {item['Name']}({item['Code']}) | {item['Status']}\n"
            f"   1차:{item['Close(1차_50%)']:,}({item['Change(%)']:+.1f}%) | "
            f"2차:{item['2차매수(-5%_25%)']:,} | 3차:{item['3차매수(-10%_25%)']:,} | "
            f"손절:{item['전량손절(총시드-10%)']:,}\n"
            f"   익절:{item['1차익절(25일선/+2%↑)']:,} | "
            f"하단선:{item['Env_Lower']:,} | "
            f"이격:{item['Disp25']}%({item['Disp25_Limit']:.0f}) | "
            f"거래대금:{item['20일평균거래대금(억)']}억"
        )
    return sec_lines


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

    low_records = [r for r in all_records if r["20일평균거래대금(억)"] >= LOW_VALUE_EOK]
    top10_1eok = pick_top10_with_fallback(low_records, TARGET_COUNT)
    ok_1eok = sum(1 for r in low_records if r["All_OK"])

    high_records = [r for r in all_records if r["20일평균거래대금(억)"] >= HIGH_VALUE_EOK]
    top10_10eok = pick_top10_with_fallback(high_records, TARGET_COUNT)
    ok_10eok = sum(1 for r in high_records if r["All_OK"])

    csv_rows = []
    for item in top10_1eok:
        row_copy = dict(item)
        row_copy["구분"] = f"거래대금 {LOW_VALUE_EOK:g}억↑ TOP10"
        csv_rows.append(row_copy)
    for item in top10_10eok:
        row_copy = dict(item)
        row_copy["구분"] = f"거래대금 {HIGH_VALUE_EOK:g}억↑ TOP10"
        csv_rows.append(row_copy)

    csv_cols = [
        "구분", "Date", "Code", "Name", "Sector", "Status", "Env_Reentry", "Env_Lower",
        "Close(1차_50%)", "2차매수(-5%_25%)", "3차매수(-10%_25%)",
        "전량손절(총시드-10%)", "1차익절(25일선/+2%↑)", "5일선(잔여추세)",
        "Change(%)", "Disp25", "Disp25_Limit", "MACD_Hist", "20일평균거래대금(억)",
    ]

    lines = [
        f"=== [코스피 25일 이격도+엔벨로프] {latest_date} 1억↑ / 10억↑ TOP 10 ===",
        f"스캔: 보통주 {len(all_records)}개 (1억↑ {len(low_records)}개 / 10억↑ {len(high_records)}개)",
        "",
    ]
    lines.extend(
        format_section(
            f"[1] 거래대금 {LOW_VALUE_EOK:g}억↑ TOP {len(top10_1eok)} (충족 {ok_1eok}개)",
            top10_1eok,
        )
    )
    lines.append("")
    lines.extend(
        format_section(
            f"[2] 거래대금 {HIGH_VALUE_EOK:g}억↑ TOP {len(top10_10eok)} (충족 {ok_10eok}개)",
            top10_10eok,
        )
    )

    out_df = pd.DataFrame(csv_rows)[csv_cols] if csv_rows else pd.DataFrame(columns=csv_cols)
    out_df.to_csv(f"{OUTPUT_DIR}/latest_candidates.csv", index=False, encoding="utf-8-sig")

    summary_text = "\n".join(lines)
    with open(f"{OUTPUT_DIR}/daily_report_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(summary_text)


if __name__ == "__main__":
    main()
