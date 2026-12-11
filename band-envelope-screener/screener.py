from __future__ import annotations

import argparse
from dataclasses import dataclass
from email.message import EmailMessage
import os
import smtplib
from typing import Iterable
import urllib.request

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
    env_pct: float = 0.01     # 엔벨로프 비율 고정 (0.01 = 1% 하단)
    direction: str = "lower"  # "lower" (하단 이탈 전용)
    lookback: int = 1         # 최근 N일 이내 발생 여부 (1 = 당일/최근 종가 기준)


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance가 MultiIndex 컬럼을 돌려줄 때 단일 컬럼명으로 정리합니다."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out.loc[:, ~out.columns.duplicated()].copy()
    return out


def compute_indicators(df: pd.DataFrame, cfg: ScreenerConfig) -> pd.DataFrame:
    """종가 기준 볼린저 밴드 및 엔벨로프(1%) 하단 동시 이탈 지표를 계산합니다."""
    clean_df = _flatten_columns(df)
    if clean_df.empty or "Close" not in clean_df.columns:
        return pd.DataFrame()

    data = clean_df[["Close"]].copy()
    if isinstance(data["Close"], pd.DataFrame):
        data["Close"] = data["Close"].iloc[:, 0]

    data["Close"] = pd.to_numeric(data["Close"], errors="coerce")
    data = data.dropna(subset=["Close"]).copy()
    if len(data) < cfg.period + cfg.lookback:
        return pd.DataFrame()

    # 1. 볼린저 밴드 하단 (20 SMA - k * Std)
    sma = data["Close"].rolling(window=cfg.period).mean()
    std = data["Close"].rolling(window=cfg.period).std(ddof=0)
    data["bb_mid"] = sma
    data["bb_lower"] = sma - (cfg.bb_std * std)

    # 2. 엔벨로프 하단 (20 SMA * (1 - 0.01))
    data["env_lower"] = sma * (1.0 - cfg.env_pct)

    # 3. 볼린저 밴드 하단 + 엔벨로프 하단 동시 이탈 여부
    data["break_lower"] = (data["Close"] < data["bb_lower"]) & (data["Close"] < data["env_lower"])

    return data.dropna()


def _normalize_tickers(raw_list: Iterable[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_list:
        sym = str(item).strip().upper().replace(".", "-")
        if not sym or sym in {"NAN", "NONE", "SYMBOL", "TICKER"}:
            continue
        if sym not in seen:
            seen.add(sym)
            cleaned.append(sym)
    return cleaned


def get_sp500_tickers_stable() -> list[str]:
    """여러 소스를 순서대로 시도해 S&P 500 종목 목록을 안정적으로 불러옵니다."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }

    # 1차: Wikipedia S&P 500 목록
    wiki_url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        req = urllib.request.Request(wiki_url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            html_text = resp.read().decode("utf-8", errors="ignore")
        tables = pd.read_html(html_text)
        for tbl in tables:
            if "Symbol" in tbl.columns:
                syms = _normalize_tickers(tbl["Symbol"].tolist())
                if len(syms) >= 450:
                    print(f"[INFO] S&P 500 목록 로드 성공 (Wikipedia): {len(syms)}개")
                    return syms
    except Exception as exc:
        print(f"[WARN] Wikipedia S&P 500 조회 실패, 대체 소스 시도: {exc}")

    # 2차: 공개 CSV(DataHub / GitHub datasets)
    csv_urls = [
        "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
        "https://datahub.io/core/s-and-p-500-companies/r/constituents.csv",
    ]
    for url in csv_urls:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                csv_df = pd.read_csv(resp)
            for col in ("Symbol", "symbol", "Ticker", "ticker"):
                if col in csv_df.columns:
                    syms = _normalize_tickers(csv_df[col].tolist())
                    if len(syms) >= 450:
                        print(f"[INFO] S&P 500 목록 로드 성공 (CSV): {len(syms)}개")
                        return syms
        except Exception as exc:
            print(f"[WARN] CSV 소스({url}) 조회 실패: {exc}")

    # 3차: 최소 안전 백업 리스트
    fallback = _normalize_tickers(
        ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "PLTR", "REGN", "ORCL"]
    )
    print(f"[WARN] 외부 목록 조회 실패로 백업 리스트 사용: {len(fallback)}개")
    return fallback


def get_default_tickers(market: str) -> list[str]:
    """시장별 기본 종목 리스트를 반환합니다."""
    m = market.upper()
    if m in {"KR", "KOSPI", "KOSDAQ"}:
        if fdr is not None:
            try:
                listing = fdr.StockListing("KRX")
                if not listing.empty and "Code" in listing.columns:
                    syms = _normalize_tickers(listing["Code"].head(150).tolist())
                    if syms:
                        return syms
            except Exception as exc:
                print(f"[WARN] KRX 목록 조회 실패, 기본 샘플 사용: {exc}")
        return ["005930", "000660", "035420", "035720"]
    return get_sp500_tickers_stable()


def _download_us_batch(tickers: list[str], start: str = "2026-01-01") -> dict[str, pd.DataFrame]:
    """미국장 종목을 청크 단위로 일괄 다운로드해 속도와 안정성을 높입니다."""
    frames: dict[str, pd.DataFrame] = {}
    chunk_size = 100

    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        try:
            batch_df = yf.download(
                tickers=chunk,
                start=start,
                progress=False,
                auto_adjust=True,
                group_by="ticker",
                threads=True,
            )
            if batch_df is None or batch_df.empty:
                continue

            if len(chunk) == 1:
                frames[chunk[0]] = _flatten_columns(batch_df)
            elif isinstance(batch_df.columns, pd.MultiIndex):
                top_level = set(batch_df.columns.get_level_values(0))
                for t in chunk:
                    if t in top_level:
                        frames[t] = _flatten_columns(batch_df[t])
        except Exception as exc:
            print(f"[WARN] 배치 다운로드 일부 실패({i}~{i+len(chunk)}): {exc}")

    return frames


def screen_tickers(tickers: Iterable[str], cfg: ScreenerConfig, market: str = "US") -> pd.DataFrame:
    """종목 리스트를 순회하며 볼린저+엔벨로프(1%) 하단 동시 이탈 종목을 필터링합니다."""
    clean_tickers = _normalize_tickers(tickers)
    results: list[dict] = []

    us_batch: dict[str, pd.DataFrame] = {}
    if market.upper() == "US" and len(clean_tickers) > 1:
        us_batch = _download_us_batch(clean_tickers)

    for ticker in clean_tickers:
        try:
            if market.upper() == "US" and ticker in us_batch:
                df = us_batch[ticker]
            elif market.upper() in {"KR", "KOSPI", "KOSDAQ"}:
                if fdr is None:
                    raise RuntimeError("FinanceDataReader가 설치되어 있지 않습니다.")
                df = fdr.DataReader(ticker, start="2026-01-01")
            else:
                df = yf.download(ticker, start="2026-01-01", progress=False, auto_adjust=True)

            ind = compute_indicators(df, cfg)
            if ind.empty:
                continue

            recent = ind.tail(cfg.lookback)
            lower_hits = recent[recent["break_lower"]]

            if cfg.direction == "lower" and not lower_hits.empty:
                signal_row = lower_hits.iloc[-1]
                last_row = ind.iloc[-1]
                close_val = float(last_row["Close"])
                sma_val = float(last_row["bb_mid"])
                disparity_pct = ((close_val - sma_val) / sma_val) * 100.0 if sma_val else 0.0

                results.append(
                    {
                        "ticker": ticker,
                        "signal": "LOWER_BREAKDOWN",
                        "signal_date": signal_row.name.strftime("%Y-%m-%d"),
                        "close": round(close_val, 2),
                        "sma20": round(sma_val, 2),
                        "disparity_pct": round(disparity_pct, 2),
                        "bb_lower": round(float(last_row["bb_lower"]), 2),
                        "env_lower": round(float(last_row["env_lower"]), 2),
                    }
                )
        except Exception as exc:
            print(f"[WARN] {ticker} 처리 실패: {exc}")

    if not results:
        return pd.DataFrame()

    return pd.DataFrame(results).sort_values(["disparity_pct", "ticker"]).reset_index(drop=True)


def send_email_report(df_signals: pd.DataFrame, market: str, csv_path: str) -> None:
    """기존 전략들과 동일한 EMAIL_ADDRESS / EMAIL_PASSWORD 환경변수로 메일을 발송합니다."""
    sender_email = os.getenv("EMAIL_ADDRESS") or os.getenv("GMAIL_USER")
    sender_pw = os.getenv("EMAIL_PASSWORD") or os.getenv("GMAIL_APP_PASSWORD")
    recipient = os.getenv("RECIPIENT_EMAIL") or sender_email

    if not sender_email or not sender_pw:
        print("[INFO] EMAIL_ADDRESS 또는 EMAIL_PASSWORD가 없어 메일 발송을 건너뜁니다.")
        return

    today_str = pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d")
    subject = f"[{market} 알림] 볼린저밴드+엔벨로프(1%) 하단 이탈 ({today_str})"

    if df_signals.empty:
        body = f"### [볼린저밴드 + 엔벨로프(1%) 하단 동시 이탈] ({today_str})\n\n조건 충족 종목 없음"
    else:
        try:
            table_str = df_signals.to_markdown(index=False)
        except Exception:
            table_str = df_signals.to_string(index=False)
        body = (
            f"### [볼린저밴드 + 엔벨로프(1%) 하단 동시 이탈] ({today_str}) 포착 종목 ({len(df_signals)}개)\n\n"
            f"{table_str}"
        )

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender_email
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
        smtp.login(sender_email, sender_pw)
        smtp.send_message(msg)

    print(f"[INFO] 이메일 리포트 발송 완료 -> {recipient}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bollinger Band + Envelope (1%) Lower Breakdown Screener")
    parser.add_argument(
        "--market",
        default="US",
        type=str.upper,
        choices=["KR", "US"],
        help="시장 선택 (KR 또는 US)",
    )
    parser.add_argument("--period", type=int, default=20, help="이동평균 기간 (기본 20)")
    parser.add_argument("--std", type=float, default=2.0, help="볼린저 밴드 표준편차 배수 (기본 2.0)")
    parser.add_argument("--env", type=float, default=0.01, help="엔벨로프 비율 고정 (기본 0.01 = 1%)")
    parser.add_argument(
        "--direction",
        default="lower",
        type=str.lower,
        choices=["lower"],
        help="탐지 방향 (하단 이탈 전용: lower)",
    )
    parser.add_argument("--lookback", type=int, default=1, help="최근 N일 이내 발생 여부 (기본 1)")
    parser.add_argument("--tickers", nargs="*", default=None, help="직접 지정할 종목 코드 목록")
    parser.add_argument("--output", default="signals.csv", help="결과 저장 CSV 파일명")
    args = parser.parse_args()

    cfg = ScreenerConfig(
        period=args.period,
        bb_std=args.std,
        env_pct=0.01,
        direction="lower",
        lookback=args.lookback,
    )

    tickers = args.tickers if args.tickers else get_default_tickers(args.market)
    print(f"[INFO] 스캔 대상 종목 수 ({args.market}): {len(tickers)}개 (엔벨로프 하단: 1.0%)")
    df_signals = screen_tickers(tickers, cfg, market=args.market)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    df_signals.to_csv(args.output, index=False, encoding="utf-8-sig")

    if df_signals.empty:
        print(f"하단 이탈 조건을 충족하는 종목이 없습니다. (빈 결과 파일 '{args.output}' 저장 완료)")
    else:
        print(df_signals.to_string(index=False))
        print(f"\n결과가 '{args.output}'에 저장되었습니다. (총 {len(df_signals)}개)")

    send_email_report(df_signals, market=args.market, csv_path=args.output)


if __name__ == "__main__":
    main()
