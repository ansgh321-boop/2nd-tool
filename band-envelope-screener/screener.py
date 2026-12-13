import os
import re
from dataclasses import dataclass
from io import StringIO
import requests
import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class ScreenerConfig:
    bb_window: int = 20
    bb_std: float = 2.0
    env_window: int = 20
    us_dev_normal: float = 0.10      # 미국 일반 섹터 10%
    us_dev_high_vol: float = 0.15    # 미국 고변동성/중소형 15%
    kr_dev_normal: float = 0.15      # 코스피 일반 업종 15%
    kr_dev_high_vol: float = 0.20    # 코스피 고변동성 업종 20%
    kr_min_val_eok: float = 10.0     # 코스피 20일 평균 거래대금 최소 10억 원
    chunk_size: int = 80
    output_dir: str = "data_bb_env"


US_HIGH_VOL_SECTORS = {
    "Information Technology",
    "Communication Services",
    "Consumer Discretionary",
    "Health Care",
}

KR_HIGH_VOL_KEYWORDS = [
    "반도체", "전기전자", "전자", "소프트웨어", "인터넷", "게임", "엔터", "미디어",
    "의약품", "제약", "바이오", "헬스케어", "의료", "2차전지", "배터리", "화학",
    "IT", "통신장비", "로봇", "방산", "우주", "항공", "신재생", "태양광",
]


def get_us_universe() -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0"}
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    for tbl in pd.read_html(StringIO(resp.text)):
        sym_col = next((c for c in tbl.columns if "Symbol" in str(c) or "Ticker" in str(c)), None)
        sec_col = next((c for c in tbl.columns if "Security" in str(c) or "Company" in str(c)), None)
        gics_col = next((c for c in tbl.columns if "GICS Sector" in str(c) or "Sector" in str(c)), None)
        if sym_col and sec_col and gics_col and len(tbl) >= 450:
            return pd.DataFrame({
                "Market": "US",
                "Code": tbl[sym_col].astype(str).str.strip().str.replace(".", "-", regex=False),
                "Ticker": tbl[sym_col].astype(str).str.strip().str.replace(".", "-", regex=False),
                "Name": tbl[sec_col].astype(str).str.strip(),
                "Sector": tbl[gics_col].astype(str).str.strip(),
            })
    raise ValueError("S&P 500 유니버스 로드 실패")


def get_kospi_universe(top_n: int = 500) -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0"}
    rows, seen = [], set()
    for page in range(1, 25):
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
                    "Market": "KR",
                    "Code": code,
                    "Ticker": f"{code}.KS",
                    "Name": name,
                    "Sector": "코스피",
                })
                if len(rows) >= top_n:
                    return pd.DataFrame(rows)
        if added == 0:
            break
    return pd.DataFrame(rows)


def fetch_ohlcv(tickers: list[str], period: str = "4mo") -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    if not tickers:
        return result
    try:
        raw = yf.download(
            tickers,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
    except Exception as e:
        print(f"yfinance 다운로드 예외 건너뜀: {e}")
        return result

    if raw is None or raw.empty:
        return result

    is_multi = isinstance(raw.columns, pd.MultiIndex)
    for t in tickers:
        try:
            if is_multi:
                if "Close" not in raw.columns.get_level_values(0) or t not in raw["Close"].columns:
                    continue
                sub = pd.DataFrame({
                    "Open": raw["Open"][t],
                    "High": raw["High"][t],
                    "Low": raw["Low"][t],
                    "Close": raw["Close"][t],
                    "Volume": raw["Volume"][t],
                }).dropna()
            else:
                if len(tickers) != 1:
                    continue
                sub = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
            if len(sub) >= 35:
                result[t] = sub
        except Exception:
            continue
    return result


def compute_indicators(df: pd.DataFrame, cfg: ScreenerConfig, dev_rate: float) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]

    # 볼린저밴드 (20, 2.0)
    bb_mid = close.rolling(cfg.bb_window).mean()
    bb_sd = close.rolling(cfg.bb_window).std(ddof=0)
    out["BB_Mid"] = bb_mid
    out["BB_Lower"] = bb_mid - cfg.bb_std * bb_sd

    # 엔벨로프 (20, dev_rate)
    env_mid = close.rolling(cfg.env_window).mean()
    out["Env_Mid"] = env_mid
    out["Env_Lower"] = env_mid * (1.0 - dev_rate)
    out["Disp20"] = (close / env_mid) * 100.0

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    out["MACD_Hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    return out


def get_dev_rate(market: str, sector: str, name: str, cfg: ScreenerConfig) -> float:
    if market == "US":
        return cfg.us_dev_high_vol if sector in US_HIGH_VOL_SECTORS else cfg.us_dev_normal
    text = f"{sector} {name}"
    return cfg.kr_dev_high_vol if any(kw in text for kw in KR_HIGH_VOL_KEYWORDS) else cfg.kr_dev_normal


def evaluate_ticker(row, df: pd.DataFrame, cfg: ScreenerConfig) -> dict | None:
    dev_rate = get_dev_rate(row.Market, row.Sector, row.Name, cfg)
    ind = compute_indicators(df, cfg, dev_rate)

    if pd.isna(ind["Env_Lower"].iloc[-2]) or pd.isna(ind["BB_Lower"].iloc[-1]):
        return None

    o = float(ind["Open"].iloc[-1])
    h = float(ind["High"].iloc[-1])
    l = float(ind["Low"].iloc[-1])
    c = float(ind["Close"].iloc[-1])
    prev_l = float(ind["Low"].iloc[-2])
    prev_c = float(ind["Close"].iloc[-2])

    # 코스피 최소 유동성 필터 (20일 평균 거래대금 10억 원 이상)
    if row.Market == "KR":
        avg_val_eok = float(((ind["Close"] * ind["Volume"]) / 1e8).rolling(20).mean().iloc[-1])
        if np.isnan(avg_val_eok) or avg_val_eok < cfg.kr_min_val_eok:
            return None
    else:
        avg_val_eok = 0.0

    bb_lower = float(ind["BB_Lower"].iloc[-1])
    env_lower = float(ind["Env_Lower"].iloc[-1])
    prev_env_lower = float(ind["Env_Lower"].iloc[-2])
    prev_bb_lower = float(ind["BB_Lower"].iloc[-2])

    # ① BB + 엔벨로프 동시 이탈 (종가 또는 저가 기준)
    both_break_close = (c < bb_lower) and (c < env_lower)
    both_touch_low = (l <= bb_lower) and (l <= env_lower)

    # ② 동시 이탈/터치 후 하단선 재진입 + MACD 축소 + 하락 멈춤 캔들
    touched_both_prev = (prev_l <= prev_bb_lower) and (prev_l <= prev_env_lower)
    reentry_ok = touched_both_prev and (c > env_lower)

    hist_curr = float(ind["MACD_Hist"].iloc[-1])
    hist_prev = float(ind["MACD_Hist"].iloc[-2])
    macd_shrinking = (hist_curr < 0) and (hist_curr > hist_prev)

    candle_range = h - l
    lower_wick = min(o, c) - l
    body = abs(c - o)
    candle_ok = (
        (candle_range > 0 and (lower_wick / candle_range) >= 0.35 and lower_wick >= body)
        or ((c > o) and (l >= prev_l * 0.995))
    )

    if not (both_break_close or both_touch_low or reentry_ok):
        return None

    if reentry_ok and macd_shrinking and candle_ok:
        signal_type = "★반등확정 (BB+Env 재진입+MACD+캔들)"
        rank = 0
    elif reentry_ok:
        signal_type = "재진입 (BB+Env 하단 복귀 · MACD/캔들 대기)"
        rank = 1
    elif both_break_close:
        signal_type = "동시이탈 (BB+Env 종가 하단 이탈)"
        rank = 2
    else:
        signal_type = "장중터치 (BB+Env 하단 장중 터치)"
        rank = 3

    price_fmt = round(c, 2) if row.Market == "US" else int(round(c))
    bb_fmt = round(bb_lower, 2) if row.Market == "US" else int(round(bb_lower))
    env_fmt = round(env_lower, 2) if row.Market == "US" else int(round(env_lower))
    ma20_fmt = round(float(ind["Env_Mid"].iloc[-1]), 2) if row.Market == "US" else int(round(float(ind["Env_Mid"].iloc[-1])))

    return {
        "Date": ind.index.max().strftime("%Y-%m-%d"),
        "Market": row.Market,
        "Code": row.Code,
        "Name": row.Name,
        "Sector": row.Sector,
        "Rank": rank,
        "Signal": signal_type,
        "Close": price_fmt,
        "Change(%)": round(((c - prev_c) / prev_c) * 100, 2),
        "BB_Lower(20,2)": bb_fmt,
        "Env_Lower": env_fmt,
        "Env_Dev(%)": int(round(dev_rate * 100)),
        "MA20(목표)": ma20_fmt,
        "Disp20_Ref": round(float(ind["Disp20"].iloc[-1]), 2),
        "MACD_Hist": round(hist_curr, 4),
        "20일거래대금(억)": round(avg_val_eok, 1) if row.Market == "KR" else None,
    }


def main():
    cfg = ScreenerConfig()
    os.makedirs(cfg.output_dir, exist_ok=True)

    us_df = get_us_universe()
    kr_df = get_kospi_universe(top_n=500)
    universe = pd.concat([us_df, kr_df], ignore_index=True)

    hits = []
    for start in range(0, len(universe), cfg.chunk_size):
        chunk = universe.iloc[start:start + cfg.chunk_size]
        ohlcv_map = fetch_ohlcv(chunk["Ticker"].tolist(), period="4mo")
        for row in chunk.itertuples(index=False):
            df = ohlcv_map.get(row.Ticker)
            if df is None:
                continue
            res = evaluate_ticker(row, df, cfg)
            if res:
                hits.append(res)

    cols = [
        "Date", "Market", "Code", "Name", "Sector", "Signal",
        "Close", "Change(%)", "BB_Lower(20,2)", "Env_Lower", "Env_Dev(%)",
        "MA20(목표)", "Disp20_Ref", "MACD_Hist", "20일거래대금(억)",
    ]

    if hits:
        hits_sorted = sorted(hits, key=lambda x: (x["Rank"], x["Market"], x["Disp20_Ref"]))
        out_df = pd.DataFrame(hits_sorted)[cols]
    else:
        out_df = pd.DataFrame(columns=cols)

    out_df.to_csv(f"{cfg.output_dir}/latest_candidates.csv", index=False, encoding="utf-8-sig")

    lines = [
        f"=== [BB(20,2) + 엔벨로프(10~20%)] 동시 이탈 · 재진입 스캔 ({len(hits)}건) ===",
        "설정: 미국(S&P500) 10%/15% · 코스피(상위500, 거래대금 10억↑) 15%/20%",
        "",
    ]
    if hits:
        for i, item in enumerate(sorted(hits, key=lambda x: (x["Rank"], x["Disp20_Ref"]))[:30], 1):
            unit = "$" if item["Market"] == "US" else "원"
            lines.append(
                f"{i}. [{item['Market']}] {item['Code']} ({item['Name']}) | {item['Signal']}\n"
                f"   · 종가: {item['Close']}{unit} ({item['Change(%)']:+.2f}%) | BB하단: {item['BB_Lower(20,2)']}{unit} | Env하단(-{item['Env_Dev(%)']}%): {item['Env_Lower']}{unit} | 20일선: {item['MA20(목표)']}{unit}"
            )
    else:
        lines.append("오늘 BB(20,2)와 엔벨로프 하단을 동시에 이탈하거나 재진입한 종목이 0개입니다.")

    report = "\n".join(lines)
    with open(f"{cfg.output_dir}/daily_report_summary.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
