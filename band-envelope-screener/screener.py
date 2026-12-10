from __future__ import annotations

import argparse
from dataclasses import dataclass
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


def compute_indicators(df: pd.DataFrame, cfg: ScreenerConfig) -> pd.DataFrame:
    """종가 기준 볼린저 밴드 및 엔벨로프 지표를 계산합니다."""
    if df is None or df.empty or "Close" not in df.columns:
        return pd.DataFrame()

    data = df[["Open", "High", "Low", "Close", "Volume"]].copy() if all(
        c in df.columns for c in ["Open", "High", "Low", "Close", "Volume"]
    ) else df[["Close"]].copy()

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


def fetch_ohlcv(ticker: str, market: str = "KR", start: str = "2026-01-01") -> pd.DataFrame:
    """시장에 따라 일봉 데이터를 가져옵니다."""
    market = market.upper()
    if market in {"KR", "KOSPI", "KOSDAQ"}:
        return fdr.DataReader(ticker, start=start)
    return yf.download(ticker, start=start, progress=False, auto_adjust=True)


def screen_tickers(tickers: Iterable[str], cfg: ScreenerConfig, market: str = "KR") -> pd.DataFrame:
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


def get_default_tickers(market: str) -> list[str]:
    """기본 샘플 종목 리스트를 반환합니다."""
    if market.upper() in {"KR", "KOSPI", "KOSDAQ"}:
        # KRX 상장 종목 중 일부 예시 (실사용 시 KRX 전체 리스트 또는 CSV 로드 권장)
        listing = fdr.StockListing("KRX")
        if not listing.empty and "Code" in listing.columns:
            return listing["Code"].head(100).tolist()
        return ["005930", "000660", "035420", "035720"]
    return ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Bollinger Band + Envelope Screener")
    parser.add_argument("--market", default="KR", choices=["KR", "US"], help="시장 선택 (KR 또는 US)")
    parser.add_argument("--period", type=int, default=20, help="이동평균 기간 (기본 20)")
    parser.add_argument("--std", type=float, default=2.0, help="볼린저 밴드 표준편차 배수 (기본 2.0)")
    parser.add_argument("--env", type=float, default=0.05, help="엔벨로프 비율, 예: 0.05 = 5%% (기본 0.05)")
    parser.add_argument("--direction", default="both", choices=["upper", "lower", "both"], help="탐지 방향")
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
    df_signals = screen_tickers(tickers, cfg, market=args.market)

    if df_signals.empty:
        print("조건을 충족하는 종목이 없습니다.")
        return

    print(df_signals.to_string(index=False))
    df_signals.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\n결과가 '{args.output}'에 저장되었습니다. (총 {len(df_signals)}개)")


if __name__ == "__main__":
    main()
