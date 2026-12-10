from __future__ import annotations

import io
import os
import smtplib
import time
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf


def get_sp500_tickers() -> list[str]:
    """위키피디아에서 S&P 500 티커 목록을 가져옵니다."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    df = tables[0]
    tickers = (
        df["Symbol"]
        .astype(str)
        .str.strip()
        .str.replace(".", "-", regex=False)
        .tolist()
    )
    return sorted(set(tickers))


def get_russell2000_top500_tickers(
    csv_path: str = "data/russell2000_top500.csv",
) -> list[str]:
    """러셀 2000 상위 500개 CSV가 있으면 읽고, 없으면 기본 폴백 리스트를 반환합니다."""
    path = Path(csv_path)
    if path.exists():
        df = pd.read_csv(path)
        col = "Symbol" if "Symbol" in df.columns else df.columns[0]
        tickers = (
            df[col]
            .dropna()
            .astype(str)
            .str.strip()
            .str.replace(".", "-", regex=False)
            .tolist()
        )
        return tickers[:500]

    return [
        "SMCI", "IONQ", "RKLB", "SOUN", "CVNA", "UPST", "HIMS", "ASTS", "LUNR", "JOBY",
        "ACHR", "MARA", "RIOT", "CLSK", "CORT", "TGTX", "SMMT", "CRNX", "KRYS", "ALKS",
    ]


def compute_wilder_rsi(series: pd.Series, period: int) -> pd.Series:
    """Wilder 방식 RSI를 계산합니다."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame | None:
    """코너스 RSI(2) 및 20일선 이격도·MACD 지표를 계산합니다."""
    if df is None or df.empty or len(df) < 220:
        return None

    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float)

    ma5 = close.rolling(window=5).mean()
    ma20 = close.rolling(window=20).mean()
    ma200 = close.rolling(window=200).mean()
    dollar_vol_20d = (close * volume).rolling(window=20).mean()

    rsi2 = compute_wilder_rsi(close, 2)

    diff = close.diff()
    streak = pd.Series(0.0, index=close.index)
    curr = 0.0
    for idx in range(1, len(close)):
        d = diff.iloc[idx]
        if pd.isna(d) or d == 0:
            curr = 0.0
        elif d > 0:
            curr = curr + 1.0 if curr > 0 else 1.0
        else:
            curr = curr - 1.0 if curr < 0 else -1.0
        streak.iloc[idx] = curr

    rsi_streak = compute_wilder_rsi(streak, 2)
    ret1 = close.pct_change()
    pct_rank_100 = ret1.rolling(window=100).apply(
        lambda x: float((pd.Series(x).rank(pct=True).iloc[-1]) * 100.0),
        raw=False,
    )
    connors_rsi2 = (rsi2 + rsi_streak + pct_rank_100) / 3.0

    disparity20_pct = ((close / ma20) - 1.0) * 100.0

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - signal_line

    out = pd.DataFrame(
        {
            "close": close,
            "ma5": ma5,
            "ma20": ma20,
            "ma200": ma200,
            "dollar_vol_20d": dollar_vol_20d,
            "rsi2": rsi2,
            "connors_rsi2": connors_rsi2,
            "disparity20_pct": disparity20_pct,
            "macd_hist": macd_hist,
        },
        index=df.index,
    ).dropna()

    return out if len(out) >= 3 else None


def download_batch_histories(
    tickers: list[str], batch_size: int = 50, period: str = "1y"
) -> dict[str, pd.DataFrame]:
    """배치 단위로 yfinance 일봉 데이터를 다운로드합니다."""
    histories: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), batch_size):
        chunk = tickers[i : i + batch_size]
        try:
            data = yf.download(
                tickers=chunk,
                period=period,
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as exc:
            print(f"[WARN] Batch {i}~{i+len(chunk)} download error: {exc}")
            continue

        if len(chunk) == 1:
            t = chunk[0]
            if isinstance(data, pd.DataFrame) and not data.empty:
                histories[t] = data
        else:
            for t in chunk:
                try:
                    sub = data[t]
                    if isinstance(sub, pd.DataFrame) and not sub.empty:
                        histories[t] = sub.dropna(how="all")
                except (KeyError, TypeError):
                    continue

        time.sleep(0.5)
    return histories


def select_lists(
    universe_map: dict[str, list[str]],
    min_dollar_vol_20d: float = 20_000_000.0,
    max_disparity20_pct: float = -10.0,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """코너스 RSI(2) TOP 10과 이격도·MACD 반등 TOP 10을 중복 제한 없이 각각 추출합니다."""
    connors_rows: list[dict] = []
    disparity_rows: list[dict] = []
    latest_dates: list[str] = []

    for universe_name, tickers in universe_map.items():
        print(f"[{universe_name}] {len(tickers)}개 종목 조회 중...")
        histories = download_batch_histories(tickers, batch_size=50, period="1y")

        for ticker, df in histories.items():
            ind = compute_indicators(df)
            if ind is None:
                continue

            trade_date = str(ind.index[-1].date())
            latest_dates.append(trade_date)

            last = ind.iloc[-1]
            prev1 = ind.iloc[-2]
            prev2 = ind.iloc[-3]

            if pd.isna(last["dollar_vol_20d"]) or last["dollar_vol_20d"] < min_dollar_vol_20d:
                continue

            p1 = float(last["close"])
            ma5_val = float(last["ma5"])
            ma20_val = float(last["ma20"])
            avg_3split = p1 * 0.9625
            stop_m10_approx = avg_3split * 0.90

            if last["close"] > last["ma200"] and last["connors_rsi2"] <= 25.0:
                connors_rows.append(
                    {
                        "date": trade_date,
                        "universe": universe_name,
                        "ticker": ticker,
                        "close": round(p1, 2),
                        "connors_rsi2": round(float(last["connors_rsi2"]), 2),
                        "rsi2": round(float(last["rsi2"]), 2),
                        "ma5": round(ma5_val, 2),
                        "stop_7pct": round(p1 * 0.93, 2),
                        "dollar_vol_m": round(float(last["dollar_vol_20d"]) / 1_000_000, 1),
                    }
                )

            hist_rebound = (last["macd_hist"] > prev1["macd_hist"]) and (
                prev1["macd_hist"] <= prev2["macd_hist"] or prev1["macd_hist"] < 0
            )
            if last["disparity20_pct"] <= max_disparity20_pct and hist_rebound:
                disparity_rows.append(
                    {
                        "date": trade_date,
                        "universe": universe_name,
                        "ticker": ticker,
                        "close": round(p1, 2),
                        "disparity20_pct": round(float(last["disparity20_pct"]), 2),
                        "macd_hist": round(float(last["macd_hist"]), 4),
                        "buy_50": round(p1, 2),
                        "buy_25_m5": round(p1 * 0.95, 2),
                        "buy_25_m10": round(p1 * 0.90, 2),
                        "tp_half_plus2": round(p1 * 1.02, 2),
                        "tp_half_ma20": round(ma20_val, 2),
                        "trail_ma5": round(ma5_val, 2),
                        "stop_m10_ref": round(stop_m10_approx, 2),
                        "dollar_vol_m": round(float(last["dollar_vol_20d"]) / 1_000_000, 1),
                    }
                )

    latest_trade_date = max(latest_dates) if latest_dates else "N/A"

    connors_df = (
        pd.DataFrame(connors_rows)
        .sort_values(by=["connors_rsi2", "dollar_vol_m"], ascending=[True, False])
        .head(10)
        .reset_index(drop=True)
        if connors_rows
        else pd.DataFrame()
    )

    disparity_df = (
        pd.DataFrame(disparity_rows)
        .sort_values(by=["disparity20_pct", "dollar_vol_m"], ascending=[True, False])
        .head(10)
        .reset_index(drop=True)
        if disparity_rows
        else pd.DataFrame()
    )

    return connors_df, disparity_df, latest_trade_date


def build_summary_text(
    connors_df: pd.DataFrame,
    disparity_df: pd.DataFrame,
    latest_trade_date: str,
) -> str:
    lines: list[str] = [
        f"미국장 코너스 RSI(2) & 이격도·MACD 리포트 (데이터 기준일: {latest_trade_date})",
        "=" * 68,
        "",
        "[1] 코너스 RSI(2) TOP 10 (중복 허용)",
    ]
    if connors_df.empty:
        lines.append("  - 조건 충족 종목 없음")
    else:
        for idx, row in connors_df.iterrows():
            lines.append(
                f"  {idx+1:2d}. {row['ticker']} ({row['universe']}) | 종가 ${row['close']} | "
                f"CRSI2 {row['connors_rsi2']} (RSI2 {row['rsi2']}) | "
                f"5일선 ${row['ma5']} | -7%손절 ${row['stop_7pct']}"
            )

    lines.extend(["", "[2] 이격도·MACD 반등 TOP 10 (중복 허용 / 50:25:25 분할·총시드 -10%)"])
    if disparity_df.empty:
        lines.append("  - 조건 충족 종목 없음")
    else:
        for idx, row in disparity_df.iterrows():
            lines.append(
                f"  {idx+1:2d}. {row['ticker']} ({row['universe']}) | 종가 ${row['close']} | "
                f"이격 {row['disparity20_pct']}% | MACD {row['macd_hist']} | "
                f"분할 ${row['buy_50']}/${row['buy_25_m5']}/${row['buy_25_m10']} | "
                f"절반익절 +2%(${row['tp_half_plus2']})·20일선(${row['tp_half_ma20']}) | "
                f"5일선 ${row['trail_ma5']} | -10%손절참고 ${row['stop_m10_ref']}"
            )

    return "\n".join(lines)


def send_telegram_if_configured(text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for chunk_start in range(0, len(text), 3800):
        chunk = text[chunk_start : chunk_start + 3800]
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": chunk},
            timeout=15,
        )
        resp.raise_for_status()


def send_email_if_configured(subject: str, body: str) -> None:
    sender = os.getenv("GMAIL_SENDER", "").strip()
    password = os.getenv("GMAIL_APP_PASSWORD", "").strip()
    receiver = os.getenv("GMAIL_RECEIVER", "").strip()
    if not sender or not password or not receiver:
        return

    msg = MIMEMultipart()
    msg["From"] = sender
    msg["To"] = receiver
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as server:
        server.login(sender, password)
        server.send_message(msg)


def main() -> None:
    sp500 = get_sp500_tickers()
    r2k_top500 = get_russell2000_top500_tickers("data/russell2000_top500.csv")

    connors_df, disparity_df, latest_trade_date = select_lists(
        universe_map={"SP500": sp500, "R2K_TOP500": r2k_top500},
        min_dollar_vol_20d=20_000_000.0,
        max_disparity20_pct=-10.0,
    )

    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    connors_df.to_csv(out_dir / "connors_top10.csv", index=False)
    disparity_df.to_csv(out_dir / "disparity_macd_top10.csv", index=False)

    summary = build_summary_text(connors_df, disparity_df, latest_trade_date)
    (out_dir / "daily_report_summary.txt").write_text(summary, encoding="utf-8")

    print("\n" + summary)

    send_telegram_if_configured(summary)
    send_email_if_configured(
        subject=f"[미국장] 코너스 & 이격도·MACD TOP 10 ({latest_trade_date})",
        body=summary,
    )


if __name__ == "__main__":
    main()
