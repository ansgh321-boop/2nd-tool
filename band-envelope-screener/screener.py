from __future__ import annotations

import argparse
from dataclasses import dataclass
from email.message import EmailMessage
import os
import smtplib
from typing import Iterable

try:
    import FinanceDataReader as fdr
except ImportError:
    fdr = None

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class ScreenerConfig:
    period: int = 20          # 이동평균 기간
    bb_std: float = 2.0       # 볼린저 밴드 표준편차 배수
    env_pct: float = 0.05     # 엔벨로프 비율 (0.05 = ±5%)
    direction: str = "both"   # "upper" (상단 돌파), "lower" (하단 이탈), "both" (양방향)
    lookback: int = 1         # 최근 N일 이내 발생 여부 (1 = 당일/최근 종가 기준)


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance가 MultiIndex 컬럼을 돌려줄 때 단일 컬럼명으로 정리합니다."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    # 중복 컬럼명이 생기면 첫 번째 것만 사용
    out = out.loc[:, ~out.columns.duplicated()].copy()
    return out


def compute_indicators(df: pd.DataFrame, cfg: ScreenerConfig) -> pd.DataFrame:
    """종가 기준 볼린저 밴드 및 엔벨로프 지표를 계산합니다."""
    clean_df = _flatten_columns(df)
    if clean_df.empty or "Close" not in clean_df.columns:
        return pd.DataFrame()

    cols = ["Open", "High", "Low", "Close", "Volume"]
    data = clean_df[cols].copy() if all(c in clean_df.columns for c in cols) else clean_df[["Close"]].copy()

    if isinstance(data["Close"], pd.DataFrame):
        data["Close"] = data["Close"].iloc[:, 0]

    data["Close"] = pd.to_numeric(data["Close"], errors="coerce")
    data = data.dropna(subset=["Close"]).copy()
    if len(data) < cfg.period + cfg.lookback:
        return pd.DataFrame()

    # 1. 볼린저 밴드 (Simple Moving Average ± k * Std)
    sma = data["Close"].rolling(window=cfg.period).mean()
    std = data["Close"].rolling(window=cfg.period).std(ddof=0)
    data["bb_mid"] = sma
    data["bb_upper"] = sma + (cfg.bb_std * std)
    data["bb_lower"] = sma - (cfg.bb_std * std)

    # 2. 엔벨로프 (SMA * (1 ± pct))
    data["env_upper"] = sma * (1.0 + cfg.env_pct)
    data["env_lower"] = sma * (1.0 - cfg.env_pct)

    # 3. 동시 상단 돌파 / 하단 이탈 여부
    data["break_upper"] = (data["Close"] > data["bb_upper"]) & (data["Close"] > data["env_upper"])
    data["break_lower"] = (data["Close"] < data["bb_lower"]) & (data["Close"] < data["env_lower"])

    return data.dropna()


def fetch_ohlcv(ticker: str, market: str = "US", start: str = "2026-01-01") -> pd.DataFrame:
    """시장에 따라 최근 일봉 데이터를 가져옵니다."""
    market = market.upper()
    if market in {"KR", "KOSPI", "KOSDAQ"}:
        if fdr is None:
            raise RuntimeError("FinanceDataReader가 설치되어 있지 않습니다.")
        return fdr.DataReader(ticker, start=start)
    return yf.download(ticker, start=start, progress=False, auto_adjust=True)


def get_sp500_tickers_live() -> list[str]:
    """실행 시점에 최신 S&P 500 종목 리스트를 불러옵니다."""
    import urllib.request

    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            html_text = resp.read().decode("utf-8", errors="ignore")

        tables = pd.read_html(html_text)
        for tbl in tables:
            if "Symbol" in tbl.columns:
                syms = (
                    tbl["Symbol"]
                    .astype(str)
                    .str.strip()
                    .str.replace(".", "-", regex=False)
                    .tolist()
                )
                syms = [s for s in syms if s and s != "nan"]
                if len(syms) >= 400:
                    return syms
    except Exception as exc:
        print(f"[WARN] 최신 S&P 500 목록 조회 실패, 백업 리스트 사용: {exc}")

    return ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "PLTR", "REGN", "ORCL"]

def get_default_tickers(market: str) -> list[str]:
    """시장별 최신 기본 종목 리스트를 반환합니다."""
    m = market.upper()
    if m in {"KR", "KOSPI", "KOSDAQ"}:
        if fdr is not None:
            try:
                listing = fdr.StockListing("KRX")
                if not listing.empty and "Code" in listing.columns:
                    return listing["Code"].head(150).tolist()
            except Exception as exc:
                print(f"[WARN] KRX 목록 조회 실패, 기본 샘플 사용: {exc}")
        return ["005930", "000660", "035420", "035720"]
    return get_sp500_tickers_live()


def screen_tickers(tickers: Iterable[str], cfg: ScreenerConfig, market: str = "US") -> pd.DataFrame:
    """종목 리스트를 순회하며 조건에 맞는 종목을 필터링합니다."""
    results: list[dict] = []

    for raw_ticker in tickers:
        ticker = str(raw_ticker).strip()
        if not ticker:
            continue

        try:
            df = fetch_ohlcv(ticker, market=market)
            ind = compute_indicators(df, cfg)
            if ind.empty:
                continue

            recent = ind.tail(cfg.lookback)
            upper_hits = recent[recent["break_upper"]]
            lower_hits = recent[recent["break_lower"]]

            matched_signal = None
            signal_row = None

            if cfg.direction in {"upper", "both"} and not upper_hits.empty:
                matched_signal = "UPPER_BREAKOUT"
                signal_row = upper_hits.iloc[-1]
            elif cfg.direction in {"lower", "both"} and not lower_hits.empty:
                matched_signal = "LOWER_BREAKDOWN"
                signal_row = lower_hits.iloc[-1]

            if matched_signal is not None and signal_row is not None:
                last_row = ind.iloc[-1]
                results.append(
                    {
                        "ticker": ticker,
                        "signal": matched_signal,
                        "signal_date": signal_row.name.strftime("%Y-%m-%d"),
                        "close": round(float(last_row["Close"]), 2),
                        "sma": round(float(last_row["bb_mid"]), 2),
                        "bb_upper": round(float(last_row["bb_upper"]), 2),
                        "env_upper": round(float(last_row["env_upper"]), 2),
                        "bb_lower": round(float(last_row["bb_lower"]), 2),
                        "env_lower": round(float(last_row["env_lower"]), 2),
                    }
                )
        except Exception as exc:
            print(f"[WARN] {ticker} 처리 실패: {exc}")

    if not results:
        return pd.DataFrame()

    return pd.DataFrame(results).sort_values(["signal", "ticker"]).reset_index(drop=True)


def send_email_report(df_signals: pd.DataFrame, market: str, csv_path: str) -> None:
    """기존 전략들과 동일한 시크릿 환경변수로 메일 리포트를 발송합니다."""
    gmail_user = os.getenv("GMAIL_USER")
    gmail_pw = os.getenv("GMAIL_APP_PASSWORD")
    recipient = os.getenv("RECIPIENT_EMAIL", gmail_user)

    if not gmail_user or not gmail_pw:
        print("[INFO] GMAIL_USER 또는 GMAIL_APP_PASSWORD가 없어 메일 발송을 건너뜁니다.")
        return

    today_str = pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d")
    subject = f"[{market} 알림] 볼린저밴드+엔벨로프 동시 이탈 TOP ({today_str})"

    if df_signals.empty:
        body = f"### [볼린저밴드 + 엔벨로프 동시 돌파/이탈] ({today_str})\n\n조건 충족 종목 없음"
    else:
        try:
            table_str = df_signals.to_markdown(index=False)
        except Exception:
            table_str = df_signals.to_string(index=False)
        body = (
            f"### [볼린저밴드 + 엔벨로프 동시 돌파/이탈] ({today_str}) 추천 종목 ({len(df_signals)}개)\n\n"
            f"{table_str}"
        )

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = gmail_user
    msg["To"] = recipient
    msg.set_content(body)

    if csv_path and os.path.exists(csv_path):
        with open(csv_path, "rb") as f:
            msg.add_attachment(
                f.read(),
                maintype="text",
                subtype="csv",
                filename=os.path.basename(csv_path),
            )

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(gmail_user, gmail_pw)
        smtp.send_message(msg)

    print(f"[INFO] 이메일 리포트 발송 완료 -> {recipient}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bollinger Band + Envelope Screener")
    parser.add_argument(
        "--market",
        default="US",
        type=str.upper,
        choices=["KR", "US"],
        help="시장 선택 (KR 또는 US)",
    )
    parser.add_argument("--period", type=int, default=20, help="이동평균 기간 (기본 20)")
    parser.add_argument("--std", type=float, default=2.0, help="볼린저 밴드 표준편차 배수 (기본 2.0)")
    parser.add_argument("--env", type=float, default=0.05, help="엔벨로프 비율, 예: 0.05 = 5%% (기본 0.05)")
    parser.add_argument(
        "--direction",
        default="both",
        type=str.lower,
        choices=["upper", "lower", "both"],
        help="탐지 방향",
    )
    parser.add_argument("--lookback", type=int, default=1, help="최근 N일 내 발생 여부 (기본 1)")
    parser.add_argument("--tickers", nargs="*", default=None, help="직접 지정할 종목 코드 목록")
    parser.add_argument("--output", default="signals.csv", help="결과 저장 CSV 파일명")
    args = parser.parse_args()

    cfg = ScreenerConfig(
        period=args.period,
        bb_std=args.std,
        env_pct=args.env,
        direction=args.direction,
        lookback=args.lookback,
    )

    tickers = args.tickers if args.tickers else get_default_tickers(args.market)
    print(f"[INFO] 스캔 대상 종목 수 ({args.market}): {len(tickers)}개")
    df_signals = screen_tickers(tickers, cfg, market=args.market)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    df_signals.to_csv(args.output, index=False, encoding="utf-8-sig")

    if df_signals.empty:
        print(f"조건을 충족하는 종목이 없습니다. (빈 결과 파일 '{args.output}' 저장 완료)")
    else:
        print(df_signals.to_string(index=False))
        print(f"\n결과가 '{args.output}'에 저장되었습니다. (총 {len(df_signals)}개)")

    send_email_report(df_signals, market=args.market, csv_path=args.output)


if __name__ == "__main__":
    main()
