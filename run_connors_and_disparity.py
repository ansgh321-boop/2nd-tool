from __future__ import annotations

import io
import os
import re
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


def fetch_iwm_top500_tickers(sp500_set: set[str]) -> list[str]:
    """iShares IWM ETF 보유종목 CSV에서 비중(시총) 상위 500개 티커를 가져옵니다."""
    url = (
        "https://www.ishares.com/us/products/239710/"
        "ishares-russell-2000-etf/1467271812596.ajax"
        "?fileType=csv&fileName=IWM_holdings&dataType=fund"
    )
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()

    lines = resp.text.splitlines()
    header_idx = None
    for idx, line in enumerate(lines[:30]):
        if line.startswith("Ticker,") or '"Ticker",' in line:
            header_idx = idx
            break

    if header_idx is None:
        raise ValueError("IWM CSV 헤더를 찾지 못했습니다.")

    csv_body = "\n".join(lines[header_idx:])
    df = pd.read_csv(io.StringIO(csv_body))

    if "Asset Class" in df.columns:
        df = df[df["Asset Class"].astype(str).str.contains("Equity", case=False, na=False)]

    if "Weight (%)" in df.columns:
        df["Weight (%)"] = pd.to_numeric(df["Weight (%)"], errors="coerce")
        df = df.sort_values(by="Weight (%)", ascending=False)

    valid_pattern = re.compile(r"^[A-Z]{1,5}(-[A-Z])?$")
    cleaned: list[str] = []
    seen: set[str] = set()

    for raw in df["Ticker"].dropna().astype(str):
        t = raw.strip().upper().replace(".", "-")
        if not valid_pattern.match(t):
            continue
        if t in sp500_set or t in seen:
            continue
        seen.add(t)
        cleaned.append(t)
        if len(cleaned) >= 500:
            break

    return cleaned


def get_russell2000_top500_tickers(
    sp500_tickers: list[str],
    csv_path: str = "data/russell2000_top500.csv",
) -> list[str]:
    """
    1순위: IWM 공식 보유종목에서 최신 상위 500개 조회 후 CSV 갱신
    2순위: 네트워크 오류 시 기존 로컬 data/russell2000_top500.csv 로드
    """
    sp500_set = set(sp500_tickers)
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        tickers = fetch_iwm_top500_tickers(sp500_set)
        if len(tickers) >= 300:
            pd.DataFrame({"Symbol": tickers}).to_csv(path, index=False)
            print(f"[INFO] IWM에서 러셀 2000 상위 {len(tickers)}개 로드 및 CSV 저장 완료")
            return tickers[:500]
    except Exception as exc:
        print(f"[WARN] IWM 실시간 조회 실패({exc}), 로컬 CSV 확인 중...")

    if path.exists():
        df = pd.read_csv(path)
        col = "Symbol" if "Symbol" in df.columns else df.columns[0]
        tickers = [
            t
            for t in (
                df[col]
                .dropna()
                .astype(str)
                .str.strip()
                .str.upper()
                .str.replace(".", "-", regex=False)
                .tolist()
            )
            if t and t not in sp500_set
        ]
        if tickers:
            print(f"[INFO] 로컬 CSV에서 러셀 2000 상위 {len(tickers[:500])}개 로드 완료")
            return tickers[:500]

    raise RuntimeError("러셀 2000 상위 500개 유니버스를 불러오지 못했습니다.")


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

    # 20일 이격도(%) = (종가 / 20일 이평선 - 1) * 100
    disparity20_pct = ((close / ma20) - 1.0) * 100.0

    # MACD(12, 26, 9) 히스토그램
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

        time.sleep(0.4)
    return histories


def select_lists(
    universe_map: dict[str, list[str]],
    min_dollar_vol_20d: float = 20_000_000.0,
    disparity_limits: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str, dict[str, int]]:
    """
    - 코너스 RSI(2) TOP 10 (중복 허용)
    - 이격도·MACD 반등 TOP 10 (중복 허용, 유니버스별 이격도 임계값 차등 적용)
    - 정규 충족 부족 시 참고용 관찰 후보 TOP 10
    """
    if disparity_limits is None:
        disparity_limits = {
            "SP500": -8.0,
            "R2K_TOP500": -12.0,
        }

    connors_rows: list[dict] = []
    disparity_rows: list[dict] = []
    watch_rows: list[dict] = []
    latest_dates: list[str] = []
    scanned_counts: dict[str, int] = {}

    for universe_name, tickers in universe_map.items():
        print(f"[{universe_name}] {len(tickers)}개 종목 조회 중...")
        histories = download_batch_histories(tickers, batch_size=50, period="1y")
        valid_count = 0
        disp_limit = disparity_limits.get(universe_name, -10.0)

        for ticker, df in histories.items():
            ind = compute_indicators(df)
            if ind is None:
                continue

            valid_count += 1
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
            disp_val = float(last["disparity20_pct"])
            avg_3split = p1 * 0.9625
            stop_m10_approx = avg_3split * 0.90

            # 1) 코너스 RSI(2) 후보 (200일선 상회 + 과매도)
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

            # 2) 이격도·MACD 반등 조건 (50일선 상승 조건 제외, 유니버스별 차등 임계값)
            hist_rebound = (last["macd_hist"] > prev1["macd_hist"]) and (
                prev1["macd_hist"] <= prev2["macd_hist"] or prev1["macd_hist"] < 0
            )
            excess_gap = round(disp_val - disp_limit, 2)  # 음수일수록 임계값보다 깊게 눌림

            row_payload = {
                "date": trade_date,
                "universe": universe_name,
                "ticker": ticker,
                "close": round(p1, 2),
                "disparity20_pct": round(disp_val, 2),
                "disp_limit": disp_limit,
                "excess_gap": excess_gap,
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

            if disp_val <= disp_limit and hist_rebound:
                disparity_rows.append(row_payload)
            elif disp_val <= (disp_limit + 3.0) and hist_rebound:
                watch_rows.append(row_payload)

        scanned_counts[universe_name] = valid_count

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
        .sort_values(by=["excess_gap", "dollar_vol_m"], ascending=[True, False])
        .head(10)
        .reset_index(drop=True)
        if disparity_rows
        else pd.DataFrame()
    )

    watch_df = (
        pd.DataFrame(watch_rows)
        .sort_values(by=["excess_gap", "dollar_vol_m"], ascending=[True, False])
        .head(10)
        .reset_index(drop=True)
        if watch_rows
        else pd.DataFrame()
    )

    return connors_df, disparity_df, watch_df, latest_trade_date, scanned_counts


def build_summary_text(
    connors_df: pd.DataFrame,
    disparity_df: pd.DataFrame,
    watch_df: pd.DataFrame,
    latest_trade_date: str,
    scanned_counts: dict[str, int],
) -> str:
    sp_cnt = scanned_counts.get("SP500", 0)
    r2k_cnt = scanned_counts.get("R2K_TOP500", 0)

    lines: list[str] = [
        f"미국장 코너스 RSI(2) & 이격도·MACD 리포트 (기준일: {latest_trade_date})",
        f"스캔 유니버스 정상 확인 -> S&P 500: {sp_cnt}개 / 러셀 2000 상위: {r2k_cnt}개 (합계 {sp_cnt + r2k_cnt}개)",
        "이격도 차등 기준 -> S&P 500: -8.0% 이하 / 러셀 2000 상위 500: -12.0% 이하 (50일선 제외)",
        "=" * 74,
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
        lines.append("  - 정규 진입 조건 충족 종목 없음")
    else:
        for idx, row in disparity_df.iterrows():
            lines.append(
                f"  {idx+1:2d}. {row['ticker']} ({row['universe']}) | 종가 ${row['close']} | "
                f"이격 {row['disparity20_pct']}% (기준 {row['disp_limit']}%) | MACD {row['macd_hist']} | "
                f"분할 ${row['buy_50']}/${row['buy_25_m5']}/${row['buy_25_m10']} | "
                f"절반익절 +2%(${row['tp_half_plus2']})·20일선(${row['tp_half_ma20']}) | "
                f"5일선 ${row['trail_ma5']} | -10%손절참고 ${row['stop_m10_ref']}"
            )

    if len(disparity_df) < 5 and not watch_df.empty:
        lines.extend(["", "[참고] 이격도 근접 관찰 후보 (임계값 +3%p 이내 · MACD 반등 중)"])
        for idx, row in watch_df.head(5).iterrows():
            lines.append(
                f"  {idx+1:2d}. {row['ticker']} ({row['universe']}) | 종가 ${row['close']} | "
                f"이격 {row['disparity20_pct']}% (기준 {row['disp_limit']}%) | MACD {row['macd_hist']}"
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
    r2k_top500 = get_russell2000_top500_tickers(
        sp500_tickers=sp500,
        csv_path="data/russell2000_top500.csv",
    )

    connors_df, disparity_df, watch_df, latest_trade_date, scanned_counts = select_lists(
        universe_map={"SP500": sp500, "R2K_TOP500": r2k_top500},
        min_dollar_vol_20d=20_000_000.0,
        disparity_limits={
            "SP500": -8.0,
            "R2K_TOP500": -12.0,
        },
    )

    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    connors_df.to_csv(out_dir / "connors_top10.csv", index=False)
    disparity_df.to_csv(out_dir / "disparity_macd_top10.csv", index=False)
    watch_df.to_csv(out_dir / "disparity_watch_top10.csv", index=False)

    summary = build_summary_text(
        connors_df, disparity_df, watch_df, latest_trade_date, scanned_counts
    )
    (out_dir / "daily_report_summary.txt").write_text(summary, encoding="utf-8")

    print("\n" + summary)

    send_telegram_if_configured(summary)
    send_email_if_configured(
        subject=f"[미국장] 코너스 & 이격도·MACD TOP 10 ({latest_trade_date})",
        body=summary,
    )


if __name__ == "__main__":
    main()
