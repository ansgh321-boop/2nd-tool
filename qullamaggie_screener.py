import os
import ssl
import smtplib
import datetime
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from io import StringIO
from email import encoders
from email.mime.base import MIMEBase
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# ==========================================
# 0. 스크리너 핵심 기준 설정
# ==========================================
MIN_PRICE = 10.0                # 최소 주가 ($10 이상)
MIN_DOLLAR_VOL = 20_000_000     # 최소 일평균 거래대금 ($2,000만 이상)
MIN_ADR_PCT = 1.5               # 최소 변동성 기준 (ADR 1.5% 미만 M&A·저변동 종목 제외)
MAX_BOX_RANGE_PCT = 15.0        # 최근 10일 횡보 박스권 최대 폭 (%)
MAX_VOL_RATIO_PCT = 90.0        # 50일 평균 대비 최근 5일 거래량 감소 기준 (%)
MIN_PIVOT_GAP_PCT = -7.0        # 10일 피벗 대비 최소 근접도 (%)

# ==========================================
# 1. 유니버스 수집 (S&P 500 + NASDAQ 100)
# ==========================================
def get_us_universe():
    headers = {"User-Agent": "Mozilla/5.0"}
    tickers = set()
    try:
        url_sp = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        res_sp = requests.get(url_sp, headers=headers, timeout=15)
        df_sp = pd.read_html(StringIO(res_sp.text))[0]
        tickers.update(df_sp["Symbol"].str.replace(".", "-", regex=False).tolist())
    except Exception as e:
        print(f"S&P 500 수집 실패: {e}")

    try:
        url_ndx = "https://en.wikipedia.org/wiki/Nasdaq-100"
        res_ndx = requests.get(url_ndx, headers=headers, timeout=15)
        tables = pd.read_html(StringIO(res_ndx.text))
        for t in tables:
            if "Ticker" in t.columns:
                tickers.update(t["Ticker"].str.replace(".", "-", regex=False).tolist())
                break
            elif "Symbol" in t.columns:
                tickers.update(t["Symbol"].str.replace(".", "-", regex=False).tolist())
                break
    except Exception as e:
        print(f"NASDAQ 100 수집 실패: {e}")

    return sorted(list(tickers))

# ==========================================
# 2. 시장 신호등 (QQQ 10일선 vs 20일선, 200일선)
# ==========================================
def check_market_signal():
    qqq = yf.download("QQQ", period="1y", progress=False, auto_adjust=True)
    if isinstance(qqq.columns, pd.MultiIndex):
        qqq.columns = qqq.columns.get_level_values(0)

    close = qqq["Close"]
    ma10 = close.rolling(10).mean().iloc[-1]
    ma20 = close.rolling(20).mean().iloc[-1]
    ma200 = close.rolling(200).mean().iloc[-1]
    curr = close.iloc[-1]

    is_green = (ma10 > ma20) and (curr > ma200)
    status = "🟢 매수 허용 (상승 추세)" if is_green else "🔴 매수 금지 (하락/조정장 - 현금 관망)"

    return {
        "status": status,
        "is_green": is_green,
        "close": round(curr, 2),
        "ma10": round(ma10, 2),
        "ma20": round(ma20, 2),
        "ma200": round(ma200, 2),
    }

# ==========================================
# 3. 쿨라메기 돌파 매매 스크리너
# ==========================================
def run_qullamaggie_screener(tickers):
    print(f"총 {len(tickers)}개 종목 데이터 다운로드 중...")
    data = yf.download(tickers, period="1y", group_by="ticker", progress=False, auto_adjust=True, threads=True)

    metrics = []
    for t in tickers:
        try:
            df = data[t].dropna()
            if len(df) < 130:
                continue

            close = df["Close"]
            high = df["High"]
            low = df["Low"]
            vol = df["Volume"]

            curr_close = close.iloc[-1]
            avg_dollar_vol = (close.iloc[-20:] * vol.iloc[-20:]).mean()
            if curr_close < MIN_PRICE or avg_dollar_vol < MIN_DOLLAR_VOL:
                continue

            # 1, 3, 6개월 수익률 (21, 63, 126 거래일)
            ret_1m = (curr_close / close.iloc[-22] - 1) * 100
            ret_3m = (curr_close / close.iloc[-64] - 1) * 100
            ret_6m = (curr_close / close.iloc[-127] - 1) * 100

            # 이동평균선 정배열 (종가 > 20일선 > 50일선)
            ma20 = close.rolling(20).mean().iloc[-1]
            ma50 = close.rolling(50).mean().iloc[-1]

            # 최근 1~3주(10거래일) 횡보 & 변동폭 축소 체크
            box_high = high.iloc[-10:].max()
            box_low = low.iloc[-10:].min()
            box_range_pct = (box_high - box_low) / box_low * 100
            pivot_gap_pct = (curr_close / box_high - 1) * 100

            # 거래량 감소 체크 (최근 5일 평균 / 최근 50일 평균)
            vol_5d = vol.iloc[-5:].mean()
            vol_50d = vol.iloc[-50:].mean()
            vol_ratio = (vol_5d / vol_50d) * 100 if vol_50d > 0 else 100

            # ADR(20일 평균 일일 변동폭 %) - M&A·초저변동 종목 제외용
            adr_20 = ((high.iloc[-20:] / low.iloc[-20:]) - 1).mean() * 100

            metrics.append({
                "Ticker": t,
                "Close": round(curr_close, 2),
                "Ret_1M(%)": round(ret_1m, 1),
                "Ret_3M(%)": round(ret_3m, 1),
                "Ret_6M(%)": round(ret_6m, 1),
                "Mom_Score": round((ret_1m + ret_3m + ret_6m) / 3, 1),
                "Pivot_10D": round(box_high, 2),
                "Pivot_Gap(%)": round(pivot_gap_pct, 2),
                "Box_Range(%)": round(box_range_pct, 2),
                "Vol_5D_vs_50D(%)": round(vol_ratio, 1),
                "ADR_20(%)": round(adr_20, 2),
                "Above_MA": (curr_close > ma20) and (ma20 > ma50)
            })
        except Exception:
            continue

    df_all = pd.DataFrame(metrics)
    if df_all.empty:
        return df_all

    # 상위 주도주 필터 (모멘텀 종합 점수 상위 10% 이내)
    cutoff = df_all["Mom_Score"].quantile(0.90)
    leaders = df_all[df_all["Mom_Score"] >= cutoff].copy()

    candidates = leaders[
        (leaders["Above_MA"] == True) &
        (leaders["Box_Range(%)"] <= MAX_BOX_RANGE_PCT) &
        (leaders["Vol_5D_vs_50D(%)"] <= MAX_VOL_RATIO_PCT) &
        (leaders["Pivot_Gap(%)"] >= MIN_PIVOT_GAP_PCT) &
        (leaders["ADR_20(%)"] >= MIN_ADR_PCT)
    ].sort_values(by="Mom_Score", ascending=False)

    return candidates.head(15)

# ==========================================
# 4. 이메일 자동 발송 (Gmail SMTP)
# ==========================================
def send_email_report(today_str, signal, candidates, csv_path):
    sender = os.environ.get("EMAIL_ADDRESS", "").strip()
    password = os.environ.get("EMAIL_PASSWORD", "").strip()

    if not sender or not password:
        print("⚠️ EMAIL_ADDRESS 또는 EMAIL_PASSWORD 환경변수가 비어 있어 이메일 발송을 건너뜁니다.")
        return

    light_emoji = "🟢" if signal["is_green"] else "🔴"
    if signal["is_green"]:
        subject = f"[쿨라메기 {light_emoji}] {today_str} 시장 신호등 및 돌파 후보 ({len(candidates)}개)"
        banner_bg = "#e8f5e9"
        banner_border = "#2e7d32"
        banner_msg = "나스닥(QQQ) 정배열 유지 중 — 돌파 및 EP 조건 충족 시 0.5% 리스크 한도로 진입 가능"
    else:
        subject = f"[쿨라메기 {light_emoji}] {today_str} 시장 신호등 · 매수 금지 (후보 {len(candidates)}개)"
        banner_bg = "#ffebee"
        banner_border = "#c62828"
        banner_msg = "경고: QQQ 10일선 < 20일선 또는 200일선 이탈 상태입니다. 원칙상 신규 돌파 매수를 금지하고 현금을 지키세요."

    display_cols = ["Ticker", "Close", "Pivot_10D", "Pivot_Gap(%)", "Box_Range(%)", "Vol_5D_vs_50D(%)", "Ret_3M(%)", "ADR_20(%)"]

    if candidates.empty:
        table_html = "<p style='color:#555;'>조건을 충족하는 돌파 대기 종목이 없습니다.</p>"
        plain_table = "조건을 충족하는 돌파 대기 종목이 없습니다."
    else:
        table_html = candidates[display_cols].to_html(index=False, border=0, classes="stock-table")
        plain_table = candidates[display_cols].to_string(index=False)

    html_body = f"""
    <html>
    <head>
      <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Malgun Gothic', sans-serif; color: #222; line-height: 1.5; }}
        .box {{ background: {banner_bg}; border-left: 5px solid {banner_border}; padding: 14px 16px; border-radius: 6px; margin-bottom: 18px; }}
        .stock-table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
        .stock-table th {{ background-color: #1f2937; color: #ffffff; padding: 8px 10px; text-align: right; }}
        .stock-table th:first-child {{ text-align: left; }}
        .stock-table td {{ border-bottom: 1px solid #e5e7eb; padding: 8px 10px; text-align: right; }}
        .stock-table td:first-child {{ text-align: left; font-weight: bold; color: #111827; }}
        .stock-table tr:nth-child(even) {{ background-color: #f9fafb; }}
        .footer {{ margin-top: 20px; font-size: 12px; color: #6b7280; border-top: 1px solid #e5e7eb; padding-top: 10px; }}
      </style>
    </head>
    <body>
      <h2>🚦 쿨라메기 돌파 매매 스크리너 ({today_str})</h2>
      <div class="box">
        <div style="font-size: 16px; font-weight: bold; margin-bottom: 6px;">시장 신호등: {signal['status']}</div>
        <div style="font-size: 13px; margin-bottom: 8px;">
          <b>QQQ 종가:</b> ${signal['close']} &nbsp;|&nbsp;
          <b>10일선:</b> ${signal['ma10']} &nbsp;|&nbsp;
          <b>20일선:</b> ${signal['ma20']} &nbsp;|&nbsp;
          <b>200일선:</b> ${signal['ma200']}
        </div>
        <div style="font-size: 13px; color: {banner_border}; font-weight: 600;">{banner_msg}</div>
      </div>

      <h3>🎯 돌파 대기 주도주 후보 ({len(candidates)}개)</h3>
      {table_html}

      <div class="footer">
        • <b>적용 필터:</b> 모멘텀 상위 10% · 정배열(종가&gt;20일&gt;50일) · 10일 박스권 {MAX_BOX_RANGE_PCT}%↓ · 거래량 {MAX_VOL_RATIO_PCT}%↓ · ADR {MIN_ADR_PCT}%↑ (M&amp;A 제외)<br>
        • <b>실전 원칙:</b> 1회 최대 손실 계좌의 0.5% 이내 · 당일 저점 이탈 시 전량 손절 · 3~5일 내 일부 익절 후 10/20일선 이탈 청산
      </div>
    </body>
    </html>
    """

    plain_text = (
        f"[쿨라메기 스크리너 {today_str}]\n"
        f"시장 신호등: {signal['status']}\n"
        f"QQQ 종가: ${signal['close']} | 10일선: ${signal['ma10']} | 20일선: ${signal['ma20']} | 200일선: ${signal['ma200']}\n"
        f"{banner_msg}\n\n"
        f"[돌파 대기 주도주 후보 ({len(candidates)}개)]\n"
        f"{plain_table}"
    )

    msg = MIMEMultipart("mixed")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = sender

    body_part = MIMEMultipart("alternative")
    body_part.attach(MIMEText(plain_text, "plain", "utf-8"))
    body_part.attach(MIMEText(html_body, "html", "utf-8"))
    msg.attach(body_part)

    if os.path.exists(csv_path):
        with open(csv_path, "rb") as f:
            part = MIMEBase("application", "octet-stream")
            part.set_payload(f.read())
        encoders.encode_base64(part)
        part.add_header("Content-Disposition", f'attachment; filename="{os.path.basename(csv_path)}"')
        msg.attach(part)

    try:
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
            server.login(sender, password)
            server.sendmail(sender, [sender], msg.as_string())
        print(f"✅ 이메일 발송 완료: {sender}")
    except Exception as e:
        print(f"❌ 이메일 발송 실패: {e}")

def main():
    os.makedirs("output", exist_ok=True)
    kst = datetime.timezone(datetime.timedelta(hours=9))
    today_str = datetime.datetime.now(kst).strftime("%Y-%m-%d")

    signal = check_market_signal()
    tickers = get_us_universe()
    candidates = run_qullamaggie_screener(tickers)

    csv_path = "output/qullamaggie_candidates.csv"
    candidates.to_csv(csv_path, index=False, encoding="utf-8-sig")

    summary_lines = [
        f"# 쿨라메기 돌파 매매 스크리너 ({today_str})",
        f"## 🚦 시장 신호등: {signal['status']}",
        f"- **QQQ 종가:** ${signal['close']} | **10일선:** ${signal['ma10']} | **20일선:** ${signal['ma20']} | **200일선:** ${signal['ma200']}",
        f"- **적용 필터:** 모멘텀 상위 10% · 정배열 · 10일 박스권 {MAX_BOX_RANGE_PCT}%↓ · 거래량 {MAX_VOL_RATIO_PCT}%↓ · **ADR {MIN_ADR_PCT}%↑ (M&A·저변동 제외)**",
        ""
    ]

    if not signal["is_green"]:
        summary_lines.append("> ⚠️ **경고:** 나스닥(QQQ) 10일선이 20일선 아래이거나 200일선 이탈 상태입니다. 쿨라메기 원칙상 **신규 돌파 매수를 금지**하고 현금을 지키세요.\n")

    summary_lines.append(f"## 🎯 돌파 대기 주도주 후보 ({len(candidates)}개)")
    if candidates.empty:
        summary_lines.append("조건을 충족하는 돌파 대기 종목이 없습니다.")
    else:
        summary_lines.append(candidates[["Ticker", "Close", "Pivot_10D", "Pivot_Gap(%)", "Box_Range(%)", "Vol_5D_vs_50D(%)", "Ret_3M(%)", "ADR_20(%)"]].to_markdown(index=False))

    with open("output/qullamaggie_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    print("\n".join(summary_lines))
    send_email_report(today_str, signal, candidates, csv_path)

if __name__ == "__main__":
    main()
