from datetime import datetime, timedelta, timezone
from email import encoders
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from io import StringIO
import os
import smtplib

import numpy as np
import pandas as pd
import requests
import yfinance as yf

KST = timezone(timedelta(hours=9))
DATA_DIR = "data"
CSV_PATH = os.path.join(DATA_DIR, "latest_candidates.csv")
SUMMARY_PATH = os.path.join(DATA_DIR, "daily_report_summary.txt")


def get_sp500_constituents() -> pd.DataFrame:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        df = tables[0].copy()
        df["Symbol"] = df["Symbol"].astype(str).str.replace(".", "-", regex=False).str.strip()
        return pd.DataFrame({
            "Ticker": df["Symbol"],
            "Name": df.get("Security", df["Symbol"]).astype(str),
            "Sector": df.get("GICS Sector", "Unknown").astype(str),
        }).drop_duplicates(subset=["Ticker"]).reset_index(drop=True)
    except Exception as exc:
        print(f"[WARN] S&P 500 목록 조회 실패, 기본 리스트 사용: {exc}")
        fallback = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "LLY", "AVGO"]
        return pd.DataFrame({"Ticker": fallback, "Name": fallback, "Sector": ["S&P 500"] * len(fallback)})


def has_upcoming_earnings_within_days(ticker: str, lookahead_days: int = 5) -> bool:
    now_utc = datetime.now(timezone.utc)
    end_utc = now_utc + timedelta(days=lookahead_days + 3)
    try:
        t = yf.Ticker(ticker)
        cal = t.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal:
            dates = cal["Earnings Date"]
            if not isinstance(dates, list):
                dates = [dates]
            for d in dates:
                if d is None:
                    continue
                dt = pd.to_datetime(d, utc=True)
                if now_utc <= dt <= end_utc:
                    return True
            return False

        ed_df = t.get_earnings_dates(limit=8)
        if ed_df is not None and not ed_df.empty:
            idx = pd.to_datetime(ed_df.index, utc=True)
            upcoming = idx[(idx >= now_utc) & (idx <= end_utc)]
            return len(upcoming) > 0
    except Exception:
        return False
    return False


def calc_wilder_rsi2_and_loc(close: pd.Series, target_rsi: float = 5.0):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=0.5, adjust=False).mean()
    avg_loss = loss.ewm(alpha=0.5, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi2 = (100.0 - (100.0 / (1.0 + rs))).fillna(100.0)

    last_close = float(close.iloc[-1])
    last_gain = float(avg_gain.iloc[-1])
    last_loss = float(avg_loss.iloc[-1])

    k = target_rsi / (100.0 - target_rsi)
    min_drop_for_target = max(0.0, (last_gain / k) - last_loss)
    loc_limit_price = round(max(0.01, last_close - min_drop_for_target), 2)

    return round(float(rsi2.iloc[-1]), 2), loc_limit_price


def screen_connors_sp500_top5(min_dollar_vol: float = 50_000_000) -> pd.DataFrame:
    try:
        yf.set_tz_cache_location("/tmp/yf_tz_cache")
    except Exception:
        pass

    sp500_df = get_sp500_constituents()
    tickers = sp500_df["Ticker"].tolist()
    meta_map = sp500_df.set_index("Ticker")[["Name", "Sector"]].to_dict("index")

    data = yf.download(
        tickers=tickers,
        period="1y",
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        threads=True,
        progress=False,
    )

    pre_filtered = []
    for ticker in tickers:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                if ticker not in data.columns.get_level_values(0):
                    continue
                df = data[ticker].dropna(subset=["Close"])
            else:
                df = data.dropna(subset=["Close"])

            if len(df) < 205:
                continue

            close = df["Close"].astype(float)
            volume = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(index=close.index, dtype=float)

            last_close = float(close.iloc[-1])
            ma5 = float(close.rolling(5).mean().iloc[-1])
            ma200 = float(close.rolling(200).mean().iloc[-1])

            if last_close <= ma200:
                continue

            if not volume.empty and volume.tail(20).notna().all():
                avg_dollar_vol_20 = float((close.tail(20) * volume.tail(20)).mean())
                if avg_dollar_vol_20 < min_dollar_vol:
                    continue

            rsi2, loc_limit = calc_wilder_rsi2_and_loc(close, target_rsi=5.0)
            disp200 = round((last_close / ma200) * 100.0, 2)

            if rsi2 < 5.0:
                status = "★강력매수(RSI2<5)"
                tier = 0
            elif rsi2 < 10.0:
                status = "분할관심(RSI2<10)"
                tier = 1
            else:
                status = "관망근접(200MA위)"
                tier = 2

            meta = meta_map.get(ticker, {"Name": ticker, "Sector": "Unknown"})
            pre_filtered.append({
                "Date": close.index[-1].strftime("%Y-%m-%d"),
                "Strategy": "Connors_RSI2",
                "Universe": "S&P 500",
                "Ticker": ticker,
                "Name": meta["Name"],
                "Sector": meta["Sector"],
                "Status": status,
                "Close": round(last_close, 2),
                "RSI2": rsi2,
                "LOC_Limit_Buy": loc_limit,
                "TP_MA5": round(ma5, 2),
                "SL_7Pct": round(last_close * 0.93, 2),
                "Disp200(%)": disp200,
                "_tier": tier,
            })
        except Exception:
            continue

    if not pre_filtered:
        return pd.DataFrame()

    pre_df = pd.DataFrame(pre_filtered).sort_values(
        by=["_tier", "RSI2", "Disp200(%)"], ascending=[True, True, False]
    )

    selected = []
    for _, row in pre_df.iterrows():
        if has_upcoming_earnings_within_days(row["Ticker"], lookahead_days=5):
            continue
        selected.append(row.drop(labels=["_tier", "Disp200(%)"]))
        if len(selected) >= 5:
            break

    return pd.DataFrame(selected).reset_index(drop=True) if selected else pd.DataFrame()


def merge_connors_and_disparity(connors_top5: pd.DataFrame, disparity_df: pd.DataFrame | None) -> pd.DataFrame:
    connors_tickers = set(connors_top5["Ticker"].tolist()) if not connors_top5.empty else set()

    if disparity_df is None or disparity_df.empty:
        disp_top5 = pd.DataFrame()
    else:
        disp_filtered = disparity_df[~disparity_df["Ticker"].isin(connors_tickers)].copy()
        disp_top5 = disp_filtered.head(5).reset_index(drop=True)
        disp_top5["Strategy"] = "Disparity_MACD"

    return pd.concat([connors_top5, disp_top5], ignore_index=True)


def send_email_with_csv(subject: str, body_text: str, attachment_path: str):
    sender = os.environ.get("EMAIL_ADDRESS") or os.environ.get("GMAIL_SENDER")
    app_password = os.environ.get("EMAIL_PASSWORD") or os.environ.get("GMAIL_APP_PASSWORD")
    receiver = os.environ.get("EMAIL_RECEIVER") or os.environ.get("GMAIL_RECEIVER") or sender

    if not sender or not app_password:
        raise ValueError("환경변수 EMAIL_ADDRESS 또는 EMAIL_PASSWORD가 설정되지 않았습니다.")

    msg = MIMEMultipart()
    msg["From"] = sender
    msg["To"] = receiver
    msg["Subject"] = subject
    msg.attach(MIMEText(body_text, "plain", "utf-8"))

    if attachment_path and os.path.exists(attachment_path):
        filename = os.path.basename(attachment_path)
        with open(attachment_path, "rb") as f:
            part = MIMEBase("application", "octet-stream")
            part.set_payload(f.read())
        encoders.encode_base64(part)
        part.add_header("Content-Disposition", "attachment", filename=filename)
        msg.attach(part)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, app_password)
        server.send_message(msg)
    print(f"[SUCCESS] 자동 메일 발송 완료: {subject} -> {receiver}")


def run_pipeline(existing_disparity_df: pd.DataFrame | None = None):
    os.makedirs(DATA_DIR, exist_ok=True)
    run_date_kst = datetime.now(KST).strftime("%Y-%m-%d")

    connors_top5 = screen_connors_sp500_top5()

    if existing_disparity_df is None and os.path.exists(CSV_PATH):
        prev_df = pd.read_csv(CSV_PATH)
        if "Strategy" in prev_df.columns:
            existing_disparity_df = prev_df[prev_df["Strategy"] == "Disparity_MACD"].copy()
        else:
            existing_disparity_df = prev_df.copy()

    combined_df = merge_connors_and_disparity(connors_top5, existing_disparity_df)
    combined_df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")

    connors_part = combined_df[combined_df["Strategy"] == "Connors_RSI2"] if "Strategy" in combined_df.columns else pd.DataFrame()
    disp_part = combined_df[combined_df["Strategy"] == "Disparity_MACD"] if "Strategy" in combined_df.columns else pd.DataFrame()

    connors_md = connors_part.to_markdown(index=False) if not connors_part.empty else "조건 충족 종목 없음"
    disp_md = disp_part.to_markdown(index=False) if not disp_part.empty else "조건 충족 종목 없음"

    report_text = "\n".join([
        f"### [1-A. 코너스 RSI(2) TOP 5 — S&P 500 전용] ({run_date_kst})",
        "- 원칙: 종가 > 200일선 / RSI(2) < 5 우선 / 5거래일 내 어닝 제외",
        "- 청산/손절: LOC 역산 상한가 / 5일선 전량 익절 / -7% 또는 7거래일 손절",
        "",
        connors_md,
        "",
        f"### [1-B. 이격도+MACD 반등 TOP 5 — 코너스 중복 제외] ({run_date_kst})",
        "- 원칙: 50일선 제외 / 20일 이격도 과매도 + MACD 음수 축소",
        "- 진입/청산: 비대칭 3분할(50:25:25) / 총 시드 -10% 손절 / 20일선(+2%↑) 절반 익절 + 잔여 5일선 추종",
        "",
        disp_md,
        "",
        "* 상세 원본 CSV 파일이 첨부되어 있습니다.",
    ])

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)

    subject = f"[S&P 500 알림] 1. 이격도+MACD 반등 ({run_date_kst})"
    send_email_with_csv(subject=subject, body_text=report_text, attachment_path=CSV_PATH)
    return combined_df


if __name__ == "__main__":
    run_pipeline()
