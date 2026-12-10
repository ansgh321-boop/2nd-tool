import os
import re
from io import StringIO
from datetime import datetime
import requests
import pandas as pd
import yfinance as yf

MA_WINDOW = 20
UNIVERSE_LIMIT = 500
MIN_AVG_TRADING_VALUE_EOK = 10.0  # 저유동성 회피 기준 (20일 평균 거래대금 10억 원 이상)
CHUNK_SIZE = 50
OUTPUT_DIR = "data_kospi_env20"

# 엔벨로프 하단선 편차율 산출용 업종 키워드 (고변동성 15% 편차 / 일반 10% 편차)
HIGH_VOL_KEYWORDS = [
    "반도체", "전기전자", "전자", "소프트웨어", "인터넷", "게임", "엔터", "미디어",
    "의약품", "제약", "바이오", "헬스케어", "의료", "2차전지", "배터리", "화학",
    "IT", "통신장비", "로봇", "방산", "우주", "항공", "신재생", "태양광",
]


def get_kospi_top500() -> pd.DataFrame:
    """코스피 보통주(우선주·스팩 제외) 중 상위 500개 종목을 가져옵니다."""
    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        rows = []
        seen_codes = set()
        for page in range(1, 30):
            url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok=0&page={page}"
            resp = requests.get(url, headers=headers, timeout=15)
            resp.encoding = "euc-kr"
            matches = re.findall(
                r'href="/item/main\.naver\?code=(\d{6})"[^>]*>([^<]+)</a>',
                resp.text,
            )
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
                if len(rows) >= UNIVERSE_LIMIT:
                    break
            if len(rows) >= UNIVERSE_LIMIT or added == 0:
                break

        if rows:
            df = pd.DataFrame(rows).head(UNIVERSE_LIMIT).reset_index(drop=True)
            print(f"네이버 코스피 상위 {len(df)}개 보통주 로드 완료")
            return df
    except Exception as e:
        print(f"네이버 상위 목록 조회 실패({e}), KRX KIND 목록으로 전환합니다.")

    kind_url = "https://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13&marketType=stockMkt"
    resp = requests.get(kind_url, headers=headers, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(StringIO(resp.text))
    df = tables[0].copy()
    code_col = next((c for c in df.columns if "종목코드" in str(c) or "코드" in str(c)), None)
    name_col = next((c for c in df.columns if "회사명" in str(c) or "종목명" in str(c)), None)
    df["Code"] = df[code_col].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
    df["Name"] = df[name_col].astype(str).str.strip()
    df = df[df["Code"].str.endswith("0") & (~df["Name"].str.contains("스팩", na=False))]
    df = df.drop_duplicates(subset=["Code"]).head(UNIVERSE_LIMIT).reset_index(drop=True)
    return pd.DataFrame({
        "Code": df["Code"].values,
        "Ticker": (df["Code"] + ".KS").values,
        "Name": df["Name"].values,
        "Sector": ["기타"] * len(df),
    })


def get_envelope_deviation(sector: str, name: str) -> tuple[float, float]:
    """20일선 엔벨로프 편차율(소수)과 [참고용] 이격도 기준선을 반환합니다."""
    text = f"{sector} {name}"
    if any(kw in text for kw in HIGH_VOL_KEYWORDS):
        return 0.15, 85.0
    return 0.10, 90.0


def classify_stock(row, t_df: pd.DataFrame, latest_date: str) -> dict | None:
    if len(t_df) < 35:
        return None

    open_s = t_df["Open"]
    high_s = t_df["High"]
    low_s = t_df["Low"]
    close_s = t_df["Close"]
    vol_s = t_df["Volume"]

    ma20 = close_s.rolling(window=MA_WINDOW).mean()
    if pd.isna(ma20.iloc[-1]) or pd.isna(ma20.iloc[-2]):
        return None

    dev_rate, ref_disp_limit = get_envelope_deviation(row.Sector, row.Name)
    lower_band = ma20 * (1.0 - dev_rate)

    prev_l = float(low_s.iloc[-2])
    prev_c = float(close_s.iloc[-2])
    prev_lower = float(lower_band.iloc[-2])

    o = float(open_s.iloc[-1])
    h = float(high_s.iloc[-1])
    l = float(low_s.iloc[-1])
    c = float(close_s.iloc[-1])
    curr_lower = float(lower_band.iloc[-1])

    touched_lower = (prev_l <= prev_lower) or (l <= curr_lower)
    is_below_lower = c < curr_lower
    is_touch_entry = touched_lower and (c >= curr_lower)

    if is_touch_entry:
        stage = "하단선 터치 진입"
    elif is_below_lower:
        stage = "하단선 이탈"
    else:
        return None

    # 보조 확인 지표: MACD(12, 26, 9) 음수 히스토그램 축소 + 하락 멈춤 캔들
    ema12 = close_s.ewm(span=12, adjust=False).mean()
    ema26 = close_s.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    hist = macd_line - macd_line.ewm(span=9, adjust=False).mean()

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

    # 저유동성 & 단독 급락 점검 플래그 (어닝 1~2주 내·개별 악재·오버행/희석은 공시/일정 수동 확인)
    avg_val_20d = float(((close_s * vol_s) / 1e8).rolling(window=20).mean().iloc[-1])
    if pd.isna(avg_val_20d):
        avg_val_20d = 0.0

    change_pct = ((c - prev_c) / prev_c) * 100
    isolated_drop_flag = change_pct <= -12.0
    low_liquidity_flag = avg_val_20d < MIN_AVG_TRADING_VALUE_EOK

    # [참고용] 20일 이격도 (추천 필터/순위에는 미사용)
    disp20_ref = (c / float(ma20.iloc[-1])) * 100
    gap_vs_lower_pct = ((c - curr_lower) / curr_lower) * 100

    return {
        "Date": latest_date,
        "Code": row.Code,
        "Name": row.Name,
        "Sector": row.Sector,
        "Stage": stage,  # "하단선 터치 진입" | "하단선 이탈"
        "Close": round(c, 0),
        "Change(%)": round(change_pct, 2),
        "MA20": round(float(ma20.iloc[-1]), 0),
        "Env_Lower": round(curr_lower, 0),
        "Gap_vs_Lower(%)": round(gap_vs_lower_pct, 2),
        "MACD_Shrinking": macd_shrinking,
        "Candle_OK": candle_ok,
        "Disp20_Ref": round(disp20_ref, 2),
        "Disp20_Ref_Limit": ref_disp_limit,
        "Avg_Val_20D(억)": round(avg_val_20d, 1),
        "Low_Liquidity_Flag": low_liquidity_flag,
        "Isolated_Drop_Flag": isolated_drop_flag,
        "Manual_Check_Note": "어닝(1~2주)·개별악재·오버행/희석 확인",
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    universe_df = get_kospi_top500()
    total_stocks = len(universe_df)

    classified = []
    latest_date = datetime.now().strftime("%Y-%m-%d")

    for start in range(0, total_stocks, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, total_stocks)
        chunk_df = universe_df.iloc[start:end]
        tickers = chunk_df["Ticker"].tolist()

        try:
            data = yf.download(
                tickers,
                period="3mo",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except Exception as e:
            print(f"청크 다운로드 오류({start + 1}~{end}): {e}")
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

            rec = classify_stock(row, t_df, latest_date)
            if rec:
                classified.append(rec)

    df = pd.DataFrame(classified)
    if not df.empty:
        # 이격도 기준 순위가 아닌 '하단선 터치 진입' 우선 및 하단선 근접 순 정렬
        stage_order = {"하단선 터치 진입": 0, "하단선 이탈": 1}
        df["_stage_rank"] = df["Stage"].map(stage_order)
        df = df.sort_values(by=["_stage_rank", "Gap_vs_Lower(%)"], ascending=[True, True]).drop(columns=["_stage_rank"]).reset_index(drop=True)

    out_path = f"{OUTPUT_DIR}/kospi500_env20_{latest_date}.csv"
    latest_path = f"{OUTPUT_DIR}/latest_env20.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    df.to_csv(latest_path, index=False, encoding="utf-8-sig")

    touch_df = df[df["Stage"] == "하단선 터치 진입"] if not df.empty else pd.DataFrame()
    break_df = df[df["Stage"] == "하단선 이탈"] if not df.empty else pd.DataFrame()

    print(f"저장 완료: {latest_path} (분류 대상 총 {len(df)}개 / 터치 진입 {len(touch_df)}개 / 하단선 이탈 {len(break_df)}개)")
    if not touch_df.empty:
        print("\n[하단선 터치 진입]")
        print(touch_df[["Code", "Name", "Close", "Change(%)", "Env_Lower", "MACD_Shrinking", "Candle_OK", "Disp20_Ref"]].to_string(index=False))
    if not break_df.empty:
        print("\n[하단선 이탈]")
        print(break_df[["Code", "Name", "Close", "Change(%)", "Env_Lower", "Gap_vs_Lower(%)", "MACD_Shrinking", "Candle_OK", "Disp20_Ref"]].to_string(index=False))


if __name__ == "__main__":
    main()
