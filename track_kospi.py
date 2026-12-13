import os
import re
from io import StringIO
import requests
import pandas as pd
import yfinance as yf

# 추천 기본값: BB(20, 2.0)과 중심선 통일 (기존 25일선 유지 원할 시 25로 변경)
MA_WINDOW = 20
BB_STD = 2.0

# 추천 코스피 엔벨로프 편차율 (일반 15% / 고변동성 20%)
ENV_NORMAL_PCT = 0.15
ENV_HIGH_VOL_PCT = 0.20

LOW_VALUE_EOK = 1.0
HIGH_VALUE_EOK = 10.0
TARGET_COUNT = 10
CHUNK_SIZE = 50
OUTPUT_DIR = "data_kospi"

# 비대칭 3분할 (50 : 25 : 25) · 손절 · 보유기간
WEIGHTS = (0.50, 0.25, 0.25)
SPLIT_DROPS = (1.00, 0.95, 0.90)
STOP_LOSS_PCT = 0.10
MAX_HOLD_DAYS = 15

HIGH_VOL_KEYWORDS = [
    "반도체", "전기전자", "전자", "소프트웨어", "인터넷", "게임", "엔터", "미디어",
    "의약품", "제약", "바이오", "헬스케어", "의료", "2차전지", "배터리", "화학",
    "IT", "통신장비", "로봇", "방산", "우주", "항공", "신재생", "태양광",
]


def get_kospi_all_universe() -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        kind_url = "https://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13&marketType=stockMkt"
        resp = requests.get(kind_url, headers=headers, timeout=15)
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "euc-kr"
        tables = pd.read_html(StringIO(resp.text))
        if tables:
            df = tables[0].copy()
            code_col = next((c for c in df.columns if "종목코드" in str(c) or "코드" in str(c)), None)
            name_col = next((c for c in df.columns if "회사명" in str(c) or "종목명" in str(c)), None)
            sec_col = next((c for c in df.columns if "업종" in str(c)), None)
            if code_col and name_col:
                df["Code"] = df[code_col].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
                df["Name"] = df[name_col].astype(str).str.strip()
                df["Sector"] = df[sec_col].fillna("기타").astype(str).str.strip() if sec_col else "기타"
                df = df[df["Code"].str.endswith("0") & (~df["Name"].str.contains("스팩", na=False))]
                df = df.drop_duplicates(subset=["Code"]).reset_index(drop=True)
                if not df.empty:
                    return pd.DataFrame({
                        "Code": df["Code"].values,
                        "Ticker": (df["Code"] + ".KS").values,
                        "Name": df["Name"].values,
                        "Sector": df["Sector"].values,
                    })
    except Exception as e:
        print(f"KIND 조회 실패({e}), 네이버 금융으로 전환합니다.")

    rows, seen = [], set()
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
            if not name or code in seen:
                continue
            seen.add(code)
            added += 1
            if code.endswith("0") and "스팩" not in name:
                rows.append({"Code": code, "Ticker": f"{code}.KS", "Name": name, "Sector": "기타"})
        if added == 0:
            break
    return pd.DataFrame(rows).drop_duplicates(subset=["Code"]).reset_index(drop=True)


def get_env_dev(sector: str, name: str) -> float:
    text = f"{sector} {name}"
    return ENV_HIGH_VOL_PCT if any(kw in text for kw in HIGH_VOL_KEYWORDS) else ENV_NORMAL_PCT


def calc_targets_and_weights(close_price: float, ma_val: float) -> dict:
    p1 = close_price * SPLIT_DROPS[0]
    p2 = close_price * SPLIT_DROPS[1]
    p3 = close_price * SPLIT_DROPS[2]

    avg_price = 1.0 / (WEIGHTS[0] / p1 + WEIGHTS[1] / p2 + WEIGHTS[2] / p3)
    stop_price = avg_price * (1.0 - STOP_LOSS_PCT)
    tp1_price = max(ma_val, close_price * 1.02)

    return {
        "Close(1차_50%)": int(round(p1)),
        "2차매수(-5%_25%)": int(round(p2)),
        "3차매수(-10%_25%)": int(round(p3)),
        "3분할평단": int(round(avg_price)),
        "전량손절(-10%)": int(round(stop_price)),
        f"1차익절({MA_WINDOW}일선/+2%↑)": int(round(tp1_price)),
        "비중_1차(%)": int(WEIGHTS[0] * 100),
        "비중_2차(%)": int(WEIGHTS[1] * 100),
        "비중_3차(%)": int(WEIGHTS[2] * 100),
        "최대보유일": MAX_HOLD_DAYS,
    }


def analyze_stock(row, t_df: pd.DataFrame, latest_date: str) -> dict | None:
    if len(t_df) < MA_WINDOW + 15:
        return None

    close = t_df["Close"]
    volume = t_df["Volume"]

    avg_value_20d = float(((close * volume) / 1e8).rolling(window=20).mean().iloc[-1])
    if pd.isna(avg_value_20d):
        avg_value_20d = 0.0

    ma5 = close.rolling(window=5).mean()
    ma_base = close.rolling(window=MA_WINDOW).mean()
    std_base = close.rolling(window=MA_WINDOW).std(ddof=0)
    bb_lower = ma_base - BB_STD * std_base

    env_dev = get_env_dev(row.Sector, row.Name)
    env_lower = ma_base * (1.0 - env_dev)
    disp_ref = (close / ma_base) * 100.0
    ref_threshold = round((1.0 - env_dev) * 100.0, 1)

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

    # ① BB(20,2) + 엔벨로프(15%/20%) 동시 이탈 및 재진입 판별
    both_touched_prev = (prev_l <= prev_bb_l) and (prev_l <= prev_env_l)
    both_break_now = (c < curr_bb_l) and (c < curr_env_l)
    env_reentry = both_touched_prev and (c > curr_env_l) and (c >= curr_bb_l)

    # 실제 하단선 동시 이탈 또는 재진입 이력이 전혀 없는 일반 추세 종목은 제외
    if not (env_reentry or both_break_now or both_touched_prev):
        return None

    # ② MACD 음수 히스토그램 축소
    hist_curr = float(hist.iloc[-1])
    hist_prev = float(hist.iloc[-2])
    macd_shrinking = (hist_curr < 0) and (hist_curr > hist_prev)

    # ③ 하락 멈춤 캔들
    candle_range = h - l
    lower_wick = min(o, c) - l
    body = abs(c - o)
    is_long_lower_wick = candle_range > 0 and (lower_wick / candle_range) >= 0.35 and lower_wick >= body
    is_bullish_hold = (c > o) and (l >= prev_l * 0.995)
    candle_ok = is_long_lower_wick or is_bullish_hold

    all_ok = env_reentry and macd_shrinking and candle_ok
    gap_vs_lower = round(((c - curr_env_l) / curr_env_l) * 100, 2)

    if all_ok:
        status = "매수 후보 (BB+엔벨 재진입+MACD+캔들)"
        priority_rank = 0
    elif env_reentry and macd_shrinking:
        status = "대기 (BB+엔벨 재진입+MACD · 캔들 대기)"
        priority_rank = 1
    elif env_reentry:
        status = "대기 (BB+엔벨 재진입 · MACD/캔들 대기)"
        priority_rank = 2
    else:
        status = "관찰 (BB+엔벨 동시 이탈 · 재진입 대기)"
        priority_rank = 3

    targets = calc_targets_and_weights(c, float(ma_base.iloc[-1]))

    return {
        "Date": latest_date,
        "Code": row.Code,
        "Name": row.Name,
        "Sector": row.Sector,
        "Priority_Rank": priority_rank,
        "All_OK": all_ok,
        "Both_Break_Now": both_break_now,
        "Env_Reentry": env_reentry,
        "MACD_Shrinking": macd_shrinking,
        "Candle_OK": candle_ok,
        "Status": status,
        **targets,
        "5일선(잔여추세)": int(round(float(ma5.iloc[-1]))),
        "BB_Lower": int(round(curr_bb_l)),
        "Env_Lower": int(round(curr_env_l)),
        "Env_Pct(%)": int(env_dev * 100),
        "Gap_vs_Lower(%)": gap_vs_lower,
        "Change(%)": round(((c - prev_c) / prev_c) * 100, 2),
        f"Disp{MA_WINDOW}_Ref": round(float(disp_ref.iloc[-1]), 2),
        f"Disp{MA_WINDOW}_Ref_Limit": ref_threshold,
        "MACD_Hist": round(hist_curr, 2),
        "20일평균거래대금(억)": round(avg_value_20d, 1),
    }


def pick_top10(records: list[dict], target_n: int = TARGET_COUNT) -> list[dict]:
    return sorted(records, key=lambda x: (x["Priority_Rank"], x["Gap_vs_Lower(%)"]))[:target_n]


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

    tp_col = f"1차익절({MA_WINDOW}일선/+2%↑)"
    disp_col = f"Disp{MA_WINDOW}_Ref"
    limit_col = f"Disp{MA_WINDOW}_Ref_Limit"

    csv_cols = [
        "구분", "Date", "Code", "Name", "Sector", "Status",
        "Env_Reentry", "Both_Break_Now", "MACD_Shrinking", "Candle_OK",
        "Close(1차_50%)", "2차매수(-5%_25%)", "3차매수(-10%_25%)",
        "3분할평단", "전량손절(-10%)", tp_col,
        "5일선(잔여추세)", "비중_1차(%)", "비중_2차(%)", "비중_3차(%)",
        "최대보유일", "BB_Lower", "Env_Lower", "Env_Pct(%)",
        "Gap_vs_Lower(%)", "Change(%)", disp_col, limit_col,
        "MACD_Hist", "20일평균거래대금(억)",
    ]

    out_df = pd.DataFrame(csv_rows)[csv_cols] if csv_rows else pd.DataFrame(columns=csv_cols)
    out_df.to_csv(f"{OUTPUT_DIR}/latest_candidates.csv", index=False, encoding="utf-8-sig")

    def format_group(title: str, items: list[dict]) -> list[str]:
        ok_cnt = sum(1 for x in items if x["All_OK"])
        sec = [f"{title} (이탈·재진입 {len(items)}개 / 정식 충족 {ok_cnt}개)"]
        if not items:
            sec.append("  · BB+엔벨로프 동시 이탈 또는 재진입 종목 0개 (관망)")
            return sec
        for idx, it in enumerate(items, 1):
            sec.append(
                f"{idx}. {it['Name']}({it['Code']}) | {it['Status']}\n"
                f"   1차:{it['Close(1차_50%)']:,}({it['Change(%)']:+}%) | "
                f"2차:{it['2차매수(-5%_25%)']:,} | 3차:{it['3차매수(-10%_25%)']:,} | "
                f"손절:{it['전량손절(-10%)']:,}\n"
                f"   익절:{it[tp_col]:,} | BB하단:{it['BB_Lower']:,} | "
                f"엔벨({it['Env_Pct(%)']}%):{it['Env_Lower']:,}({it['Gap_vs_Lower(%)']:+}%) | "
                f"[참고]이격:{it[disp_col]}% | 거래대금:{it['20일평균거래대금(억)']}억"
            )
        return sec

    lines = [
        f"=== [코스피 BB+엔벨로프 {MA_WINDOW}일선] {latest_date} 1억↑ / 10억↑ TOP 10 ===",
        f"기준: BB({MA_WINDOW}, {BB_STD}) + 엔벨로프(일반 {int(ENV_NORMAL_PCT*100)}% / 고변동 {int(ENV_HIGH_VOL_PCT*100)}%) 동시 이탈·재진입 + MACD 음수 축소 + 멈춤 캔들",
        f"스캔: 보통주 {total_stocks}개 (조건 해당: 1억↑ {len(low_records)}개 / 10억↑ {len(high_records)}개)",
        "",
        *format_group(f"[1] 거래대금 {LOW_VALUE_EOK:g}억↑ TOP 10", top10_1eok),
        "",
        *format_group(f"[2] 거래대금 {HIGH_VALUE_EOK:g}억↑ TOP 10", top10_10eok),
    ]

    summary_text = "\n".join(lines)
    with open(f"{OUTPUT_DIR}/daily_report_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(summary_text)


if __name__ == "__main__":
    main()
