import os
import re
from io import StringIO
import requests
import pandas as pd
import yfinance as yf

MA_WINDOW = 20          # 20일 이동평균선
TOP_UNIVERSE_N = 500    # 코스피 시가총액 상위 500개 보통주
LOW_VALUE_EOK = 1.0     # 1그룹 기준: 20일 평균 거래대금 1억 원 이상
HIGH_VALUE_EOK = 10.0   # 2그룹 기준: 20일 평균 거래대금 10억 원 이상
TARGET_COUNT = 10       # 각 그룹별 추출 종목 수 (상위 10개)
CHUNK_SIZE = 50
OUTPUT_DIR = "data_kospi"

# 분할 비중 및 손절/익절 참고치
WEIGHTS = (0.50, 0.25, 0.25)
SPLIT_DROPS = (0.0, 0.95, 0.90)
STOP_LOSS_PCT = 0.10
MAX_HOLD_DAYS = 15

# 고변동성 업종 키워드 → 엔벨로프 편차율 20% (참고 20일 이격도 80) / 그 외 15% (참고 85)
HIGH_VOL_KEYWORDS = [
    "반도체", "전기전자", "전자", "소프트웨어", "인터넷", "게임", "엔터", "미디어",
    "의약품", "제약", "바이오", "헬스케어", "의료", "2차전지", "배터리", "화학",
    "IT", "통신장비", "로봇", "방산", "우주", "항공", "신재생", "태양광",
]


def get_kospi_top500_universe(top_n: int = TOP_UNIVERSE_N) -> pd.DataFrame:
    """네이버 금융 시가총액 순위에서 코스피 보통주(우선주·스팩 제외) 상위 500개를 수집합니다."""
    headers = {"User-Agent": "Mozilla/5.0"}
    rows, seen = [], set()

    for page in range(1, 30):
        url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok=0&page={page}"
        resp = requests.get(url, headers=headers, timeout=15)
        resp.encoding = "euc-kr"
        matches = re.findall(r'href="/item/main\.naver\?code=(\d{6})"[^>]*>([^<]+)</a>', resp.text)
        if not matches:
            break

        added = 0
        for code, name in matches:
            name = name.strip()
            if not name or code in seen:
                continue
            seen.add(code)
            added += 1
            if code.endswith("0") and "스팩" not in name:
                rows.append({
                    "Code": code,
                    "Ticker": f"{code}.KS",
                    "Name": name,
                    "Sector": "코스피",
                })
                if len(rows) >= top_n:
                    df_out = pd.DataFrame(rows)
                    print(f"코스피 시총 상위 보통주 로드 완료: 총 {len(df_out)}개")
                    return df_out
        if added == 0:
            break

    # 예비 경로: KRX KIND 공시 목록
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
                df = df[df["Code"].str.endswith("0") & (~df["Name"].str.contains("스팩", na=False))]
                df = df.drop_duplicates(subset=["Code"]).head(top_n).reset_index(drop=True)
                return pd.DataFrame({
                    "Code": df["Code"].values,
                    "Ticker": (df["Code"] + ".KS").values,
                    "Name": df["Name"].values,
                    "Sector": ["코스피"] * len(df),
                })
    except Exception as e:
        print(f"KIND 예비 조회 실패: {e}")

    return pd.DataFrame(rows)


def get_ref_threshold(sector: str, name: str) -> float:
    text = f"{sector} {name}"
    return 80.0 if any(kw in text for kw in HIGH_VOL_KEYWORDS) else 85.0


def calc_targets_and_weights(close_price: float, ma20_val: float) -> dict:
    p1 = close_price * SPLIT_DROPS[0] if SPLIT_DROPS[0] > 0 else close_price
    p2 = close_price * SPLIT_DROPS[1]
    p3 = close_price * SPLIT_DROPS[2]

    avg_price = 1.0 / (WEIGHTS[0] / p1 + WEIGHTS[1] / p2 + WEIGHTS[2] / p3)
    stop_price = avg_price * (1.0 - STOP_LOSS_PCT)
    tp1_price = max(ma20_val, close_price * 1.02)

    return {
        "Close(1차_50%)": int(round(p1)),
        "2차매수(-5%_25%)": int(round(p2)),
        "3차매수(-10%_25%)": int(round(p3)),
        "3분할평단": int(round(avg_price)),
        "전량손절(-10%)": int(round(stop_price)),
        "1차익절(20일선/+2%↑)": int(round(tp1_price)),
        "비중_1차(%)": int(WEIGHTS[0] * 100),
        "비중_2차(%)": int(WEIGHTS[1] * 100),
        "비중_3차(%)": int(WEIGHTS[2] * 100),
        "최대보유일": MAX_HOLD_DAYS,
    }


def analyze_stock(row, t_df: pd.DataFrame, latest_date: str) -> dict | None:
    if len(t_df) < 35:
        return None

    close = t_df["Close"]
    volume = t_df["Volume"]

    avg_value_20d = float(((close * volume) / 1e8).rolling(window=20).mean().iloc[-1])
    if pd.isna(avg_value_20d):
        avg_value_20d = 0.0

    ma5 = close.rolling(window=5).mean()
    ma20 = close.rolling(window=MA_WINDOW).mean()
    disp20 = (close / ma20) * 100.0

    # 볼린저밴드 (20, 2.0) 병행 체크
    bb_sd = close.rolling(window=MA_WINDOW).std(ddof=0)
    bb_lower = ma20 - 2.0 * bb_sd

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    hist = macd_line - macd_line.ewm(span=9, adjust=False).mean()

    if pd.isna(disp20.iloc[-2]) or pd.isna(ma5.iloc[-1]) or pd.isna(ma20.iloc[-2]) or pd.isna(bb_lower.iloc[-1]):
        return None

    ref_threshold = get_ref_threshold(row.Sector, row.Name)
    env_dev = 1.0 - (ref_threshold / 100.0)  # 고변동성 0.20, 일반 0.15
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

    # 2단계 구분: ① 하단선 터치 후 재진입 vs ② 하단선 이탈
    touched_prev = prev_l <= prev_lower
    touched_today = l <= curr_lower
    is_below_now = c < curr_lower
    env_reentry = (touched_prev or touched_today) and (c >= curr_lower)
    bb_below = (l <= curr_bb_lower) or (c <= curr_bb_lower)

    # 실제 하단선 터치/이탈 이력이 없는 일반 추세 종목은 제외
    if not (env_reentry or is_below_now):
        return None

    hist_curr = float(hist.iloc[-1])
    hist_prev = float(hist.iloc[-2])
    macd_shrinking = (hist_curr < 0) and (hist_curr > hist_prev)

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
    gap_vs_lower = round(((c - curr_lower) / curr_lower) * 100, 2)

    if env_reentry:
        stage = "1단계: 하단선 터치 진입"
        if all_ok:
            status = "매수 후보 (터치 재진입+MACD+캔들)"
            priority_rank = 0
        elif macd_shrinking:
            status = "대기 (터치 재진입+MACD · 캔들 대기)"
            priority_rank = 1
        else:
            status = "대기 (터치 재진입 · MACD/캔들 대기)"
            priority_rank = 2
    else:
        stage = "2단계: 하단선 이탈"
        status = "관찰 (하단선 이탈 중 · 재안착 대기)"
        priority_rank = 3

    targets = calc_targets_and_weights(c, float(ma20.iloc[-1]))

    return {
        "Date": latest_date,
        "Code": row.Code,
        "Name": row.Name,
        "Sector": row.Sector,
        "Stage": stage,
        "Priority_Rank": priority_rank,
        "All_OK": all_ok,
        "Env_Reentry": env_reentry,
        "BB_Below": bb_below,
        "MACD_Shrinking": macd_shrinking,
        "Candle_OK": candle_ok,
        "Status": status,
        **targets,
        "5일선(잔여추세)": int(round(float(ma5.iloc[-1]))),
        "BB_Lower": int(round(curr_bb_lower)),
        "Env_Lower": int(round(curr_lower)),
        "Env_Dev(%)": int(round(env_dev * 100)),
        "Gap_vs_Lower(%)": gap_vs_lower,
        "Change(%)": round(((c - prev_c) / prev_c) * 100, 2),
        "Disp20_Ref": round(float(disp20.iloc[-1]), 2),
        "Disp20_Ref_Limit": ref_threshold,
        "MACD_Hist": round(hist_curr, 2),
        "20일평균거래대금(억)": round(avg_value_20d, 1),
    }


def pick_top10(records: list[dict], target_n: int = TARGET_COUNT) -> list[dict]:
    return sorted(records, key=lambda x: (x["Priority_Rank"], x["Gap_vs_Lower(%)"]))[:target_n]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    universe_df = get_kospi_top500_universe(TOP_UNIVERSE_N)
    total_stocks = len(universe_df)
    all_records = []
    latest_date = pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d")

    for start in range(0, total_stocks, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, total_stocks)
        chunk_df = universe_df.iloc[start:end]
        tickers = chunk_df["Ticker"].tolist()

        try:
            data = yf.download(
                tickers, period="4mo", interval="1d",
                auto_adjust=True, progress=False, threads=True,
            )
        except Exception as e:
            print(f"청크 다운로드 오류({start}~{end}): {e}")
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
    high_records = [r for r in all_records if r["20일평균거래대금(억)"] >= HIGH_VALUE_EOK]

    top10_1eok = pick_top10(low_records, TARGET_COUNT)
    top10_10eok = pick_top10(high_records, TARGET_COUNT)

    csv_rows = []
    for item in top10_1eok:
        r = dict(item)
        r["구분"] = f"거래대금 {LOW_VALUE_EOK:g}억↑ TOP10"
        csv_rows.append(r)
    for item in top10_10eok:
        r = dict(item)
        r["구분"] = f"거래대금 {HIGH_VALUE_EOK:g}억↑ TOP10"
        csv_rows.append(r)

    csv_cols = [
        "구분", "Date", "Code", "Name", "Sector", "Stage", "Status",
        "Env_Reentry", "BB_Below", "MACD_Shrinking", "Candle_OK",
        "Close(1차_50%)", "2차매수(-5%_25%)", "3차매수(-10%_25%)",
        "3분할평단", "전량손절(-10%)", "1차익절(20일선/+2%↑)",
        "5일선(잔여추세)", "비중_1차(%)", "비중_2차(%)", "비중_3차(%)",
        "최대보유일", "BB_Lower", "Env_Lower", "Env_Dev(%)",
        "Gap_vs_Lower(%)", "Change(%)", "Disp20_Ref", "Disp20_Ref_Limit",
        "MACD_Hist", "20일평균거래대금(억)",
    ]

    out_df = pd.DataFrame(csv_rows)[csv_cols] if csv_rows else pd.DataFrame(columns=csv_cols)
    out_df.to_csv(f"{OUTPUT_DIR}/latest_candidates.csv", index=False, encoding="utf-8-sig")
    print(f"저장 완료: {OUTPUT_DIR}/latest_candidates.csv (총 {len(csv_rows)}행)")


if __name__ == "__main__":
    main()
