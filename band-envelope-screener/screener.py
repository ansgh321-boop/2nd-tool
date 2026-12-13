import argparse
import os
import re
import smtplib
from dataclasses import dataclass
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from io import StringIO

import pandas as pd
import requests
import yfinance as yf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "output")


@dataclass
class ScreenerConfig:
    bb_window: int = 20
    bb_std: float = 2.0
    env_window: int = 20
    # 추천 엔벨로프 편차율 (기존 1% → 시장·변동성별 차등)
    us_env_normal: float = 0.10      # S&P 500 일반: 10%
    us_env_high_vol: float = 0.15    # S&P 500 고변동: 15%
    kr_env_normal: float = 0.15      # 코스피 일반: 15%
    kr_env_high_vol: float = 0.20    # 코스피 고변동: 20%
    kr_min_value_eok: float = 10.0   # 코스피 20일 평균 거래대금 최소 10억 원
    chunk_size: int = 50
    period: str = "4mo"
    output_dir: str = DEFAULT_OUTPUT_DIR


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


def get_sp500_universe() -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        headers=headers,
        timeout=15,
    )
    resp.raise_for_status()
    for tbl in pd.read_html(StringIO(resp.text)):
        sym = next((c for c in tbl.columns if "Symbol" in str(c)), None)
        sec = next((c for c in tbl.columns if "Security" in str(c)), None)
        gics = next((c for c in tbl.columns if "GICS Sector" in str(c)), None)
        if sym and sec and gics and len(tbl) >= 450:
            return pd.DataFrame({
                "Market": "US",
                "Ticker": tbl[sym].astype(str).str.strip().str.replace(".", "-", regex=False),
                "Name": tbl[sec].astype(str).str.strip(),
                "Sector": tbl[gics].astype(str).str.strip(),
            })
    raise ValueError("S&P 500 종목 목록 로드 실패")


def get_kr_sector_map() -> dict[str, str]:
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        url = "https://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13&marketType=stockMkt"
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "euc-kr"
        tables = pd.read_html(StringIO(resp.text))
        if tables:
            df = tables[0]
            code_col = next((c for c in df.columns if "종목코드" in str(c) or "코드" in str(c)), None)
            sec_col = next((c for c in df.columns if "업종" in str(c)), None)
            if code_col and sec_col:
                codes = df[code_col].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
                sectors = df[sec_col].fillna("코스피").astype(str).str.strip()
                return dict(zip(codes, sectors))
    except Exception:
        pass
    return {}


def get_kospi_top500_universe() -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0"}
    sector_map = get_kr_sector_map()
    rows, seen = [], set()
    for page in range(1, 25):
        url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok=0&page={page}"
        resp = requests.get(url, headers=headers, timeout=15)
        resp.encoding = "euc-kr"
        matches = re.findall(r'href="/item/main\.naver\?code=(\d{6})"[^>]*>([^<]+)</a>', resp.text)
        if not matches:
            break
        for code, name in matches:
            name = name.strip()
            if code in seen or not name:
                continue
            seen.add(code)
            if code.endswith("0") and "스팩" not in name:
                rows.append({
                    "Market": "KR",
                    "Ticker": f"{code}.KS",
                    "Name": name,
                    "Sector": sector_map.get(code, "코스피"),
                })
            if len(rows) >= 500:
                return pd.DataFrame(rows)
    return pd.DataFrame(rows)


def fetch_ohlcv(tickers: list[str], period: str) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    if not tickers:
        return result
    try:
        data = yf.download(
            tickers,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
            group_by="ticker",
        )
    except Exception as e:
        print(f"다운로드 실패: {e}")
        return result

    if data is None or data.empty:
        return result

    if not isinstance(data.columns, pd.MultiIndex):
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in data.columns]
        if len(cols) == 5:
            result[tickers[0]] = data[cols].dropna()
        return result

    lvl0 = set(data.columns.get_level_values(0))
    for t in tickers:
        try:
            if t in lvl0:
                df_t = data[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
            elif "Close" in lvl0 and t in data["Close"].columns:
                df_t = pd.DataFrame({
                    "Open": data["Open"][t],
                    "High": data["High"][t],
                    "Low": data["Low"][t],
                    "Close": data["Close"][t],
                    "Volume": data["Volume"][t],
                }).dropna()
            else:
                continue
            if not df_t.empty:
                result[t] = df_t
        except Exception:
            continue
    return result


def get_env_pct(market: str, sector: str, name: str, cfg: ScreenerConfig) -> float:
    if market == "US":
        return cfg.us_env_high_vol if sector in US_HIGH_VOL_SECTORS else cfg.us_env_normal
    text = f"{sector} {name}"
    return cfg.kr_env_high_vol if any(kw in text for kw in KR_HIGH_VOL_KEYWORDS) else cfg.kr_env_normal


def compute_indicators(df: pd.DataFrame, env_pct: float, cfg: ScreenerConfig) -> dict | None:
    if len(df) < max(cfg.bb_window, cfg.env_window) + 15:
        return None

    close = df["Close"]
    ma_bb = close.rolling(cfg.bb_window).mean()
    std_bb = close.rolling(cfg.bb_window).std(ddof=0)
    bb_lower = ma_bb - cfg.bb_std * std_bb

    ma_env = close.rolling(cfg.env_window).mean()
    env_lower = ma_env * (1.0 - env_pct)
    disp = (close / ma_env) * 100.0

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    hist = macd - macd.ewm(span=9, adjust=False).mean()

    if pd.isna(bb_lower.iloc[-2]) or pd.isna(env_lower.iloc[-2]):
        return None

    o = float(df["Open"].iloc[-1])
    h = float(df["High"].iloc[-1])
    l = float(df["Low"].iloc[-1])
    c = float(close.iloc[-1])
    prev_l = float(df["Low"].iloc[-2])
    prev_c = float(close.iloc[-2])

    curr_bb_l, prev_bb_l = float(bb_lower.iloc[-1]), float(bb_lower.iloc[-2])
    curr_env_l, prev_env_l = float(env_lower.iloc[-1]), float(env_lower.iloc[-2])

    both_break_now = (c < curr_bb_l) and (c < curr_env_l)
    both_touched_prev = (prev_l <= prev_bb_l) and (prev_l <= prev_env_l)
    reentry_ok = both_touched_prev and (c > curr_env_l) and (c >= curr_bb_l)

    if not (both_break_now or reentry_ok):
        return None

    hist_curr, hist_prev = float(hist.iloc[-1]), float(hist.iloc[-2])
    macd_shrinking = (hist_curr < 0) and (hist_curr > hist_prev)

    candle_range = h - l
    lower_wick = min(o, c) - l
    body = abs(c - o)
    candle_ok = (
        (candle_range > 0 and (lower_wick / candle_range) >= 0.35 and lower_wick >= body)
        or ((c > o) and (l >= prev_l * 0.995))
    )

    if reentry_ok and macd_shrinking and candle_ok:
        stage = "1순위: 동시이탈 후 재진입+MACD+캔들"
        rank = 0
    elif reentry_ok:
        stage = "2순위: 동시이탈 후 재진입(MACD/캔들 대기)"
        rank = 1
    else:
        stage = "관찰: BB+엔벨로프 동시 이탈 진행 중"
        rank = 2

    avg_val_eok = float(((close * df["Volume"]) / 1e8).rolling(20).mean().iloc[-1])

    return {
        "Date": df.index[-1].strftime("%Y-%m-%d"),
        "Rank": rank,
        "Stage": stage,
        "Close": round(c, 2),
        "Change(%)": round(((c - prev_c) / prev_c) * 100, 2),
        "MA20": round(float(ma_env.iloc[-1]), 2),
        "BB_Lower": round(curr_bb_l, 2),
        "Env_Lower": round(curr_env_l, 2),
        "Env_Pct(%)": int(env_pct * 100),
        "Disp20_Ref": round(float(disp.iloc[-1]), 2),
        "MACD_Shrinking": macd_shrinking,
        "Candle_OK": candle_ok,
        "Avg_Value_Eok": round(avg_val_eok, 1),
    }


def scan_market(universe: pd.DataFrame, cfg: ScreenerConfig) -> pd.DataFrame:
    cols = [
        "Date", "Market", "Ticker", "Name", "Sector", "Stage",
        "Close", "Change(%)", "MA20", "BB_Lower", "Env_Lower",
        "Env_Pct(%)", "Disp20_Ref", "MACD_Shrinking", "Candle_OK", "Avg_Value_Eok",
    ]
    results = []
    for start in range(0, len(universe), cfg.chunk_size):
        chunk = universe.iloc[start : start + cfg.chunk_size]
        ohlcv_map = fetch_ohlcv(chunk["Ticker"].tolist(), cfg.period)
        for row in chunk.itertuples(index=False):
            df_t = ohlcv_map.get(row.Ticker)
            if df_t is None:
                continue
            env_pct = get_env_pct(row.Market, row.Sector, row.Name, cfg)
            ind = compute_indicators(df_t, env_pct, cfg)
            if not ind:
                continue
            if row.Market == "KR" and ind["Avg_Value_Eok"] < cfg.kr_min_value_eok:
                continue
            results.append({
                "Market": row.Market,
                "Ticker": row.Ticker,
                "Name": row.Name,
                "Sector": row.Sector,
                **ind,
            })

    if not results:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(results).sort_values(["Rank", "Disp20_Ref"]).reset_index(drop=True)[cols]


def send_email_report(
    us_df: pd.DataFrame | None = None,
    kr_df: pd.DataFrame | None = None,
):
    email_addr = os.getenv("EMAIL_ADDRESS")
    email_pass = os.getenv("EMAIL_PASSWORD")
    to_addr = os.getenv("EMAIL_TO") or email_addr

    if not email_addr or not email_pass:
        print("EMAIL_ADDRESS 또는 EMAIL_PASSWORD 시크릿이 없어 메일 발송을 건너뜁니다.")
        return

    today = pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d")

    def format_section(title: str, df: pd.DataFrame) -> str:
        if df.empty:
            return f"■ {title}: 포착 종목 0개\n"
        lines = [f"■ {title} ({len(df)}개)"]
        for idx, r in df.head(15).iterrows():
            lines.append(
                f"{idx + 1}. {r['Ticker']} ({r['Name']}) | {r['Stage']}\n"
                f"   · 종가: {r['Close']} ({r['Change(%)']}%) | 20일선: {r['MA20']} | "
                f"BB하단: {r['BB_Lower']} | 엔벨({r['Env_Pct(%)']}%): {r['Env_Lower']} | "
                f"이격도: {r['Disp20_Ref']} | MACD축소: {r['MACD_Shrinking']} | 캔들: {r['Candle_OK']}"
            )
        return "\n".join(lines) + "\n"

    summary_parts = []
    sections = []
    if us_df is not None:
        summary_parts.append(f"미국 {len(us_df)}건")
        sections.append(format_section("미국 S&P 500", us_df))
    if kr_df is not None:
        summary_parts.append(f"코스피 {len(kr_df)}건")
        sections.append(format_section("코스피 TOP 500 (거래대금 10억↑)", kr_df))

    subject = f"[BB+엔벨로프 스크리너] {today} | {' · '.join(summary_parts)}"
    body = (
        "BB(20, 2.0) + 엔벨로프(미국 10%/15%, 코스피 15%/20%) 동시 이탈/재진입 스캔 결과입니다.\n\n"
        + "\n".join(sections)
    )

    msg = MIMEMultipart()
    msg["From"] = email_addr
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(email_addr, email_pass)
        server.send_message(msg)
    print(f"이메일 발송 완료 → {to_addr}")


def main():
    # allow_abbrev=False로 --output이 --output-dir로 오인식되는 문제 차단
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--market", default="ALL")
    parser.add_argument("--output", default=None)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args, _ = parser.parse_known_args()

    market = str(args.market).strip().upper()
    out_arg = args.output

    # 1) 워크플로우에서 --output ".../signals_US.csv" 처럼 CSV 파일 경로를 직접 넘긴 경우
    if out_arg and out_arg.lower().endswith(".csv"):
        out_path = os.path.abspath(out_arg)
        out_dir = os.path.dirname(out_path)
        os.makedirs(out_dir, exist_ok=True)
        cfg = ScreenerConfig(output_dir=out_dir)

        # --market 인자가 없으면 파일명(US / KR)에서 시장 자동 판별
        if market == "ALL":
            fname = os.path.basename(out_path).upper()
            if "US" in fname or "SP500" in fname:
                market = "US"
            elif "KR" in fname or "KOSPI" in fname:
                market = "KR"

        if market in ("US", "SP500"):
            us_df = scan_market(get_sp500_universe(), cfg)
            us_df.to_csv(out_path, index=False, encoding="utf-8-sig")
            print(f"저장 완료: {out_path} ({len(us_df)}건)")
            send_email_report(us_df=us_df)
        elif market in ("KR", "KOSPI"):
            kr_df = scan_market(get_kospi_top500_universe(), cfg)
            kr_df.to_csv(out_path, index=False, encoding="utf-8-sig")
            print(f"저장 완료: {out_path} ({len(kr_df)}건)")
            send_email_report(kr_df=kr_df)
        else:
            us_df = scan_market(get_sp500_universe(), cfg)
            kr_df = scan_market(get_kospi_top500_universe(), cfg)
            combined = pd.concat([us_df, kr_df], ignore_index=True)
            combined.to_csv(out_path, index=False, encoding="utf-8-sig")
            print(f"저장 완료: {out_path} (미국 {len(us_df)}건, 코스피 {len(kr_df)}건)")
            send_email_report(us_df=us_df, kr_df=kr_df)
        return

    # 2) 폴더 경로(--output-dir 또는 기본 output/)로 실행한 경우
    target_dir = out_arg if out_arg else args.output_dir
    if target_dir.lower().endswith(".csv"):
        target_dir = os.path.dirname(os.path.abspath(target_dir))
    os.makedirs(target_dir, exist_ok=True)
    cfg = ScreenerConfig(output_dir=target_dir)

    us_df = scan_market(get_sp500_universe(), cfg) if market in ("ALL", "US", "SP500") else None
    kr_df = scan_market(get_kospi_top500_universe(), cfg) if market in ("ALL", "KR", "KOSPI") else None

    if us_df is not None:
        us_path = os.path.join(cfg.output_dir, "signals_US.csv")
        us_df.to_csv(us_path, index=False, encoding="utf-8-sig")
        print(f"저장 완료: {us_path} ({len(us_df)}건)")
    if kr_df is not None:
        kr_path = os.path.join(cfg.output_dir, "signals_KR.csv")
        kr_df.to_csv(kr_path, index=False, encoding="utf-8-sig")
        print(f"저장 완료: {kr_path} ({len(kr_df)}건)")

    send_email_report(us_df=us_df, kr_df=kr_df)


if __name__ == "__main__":
    main()
