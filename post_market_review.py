import os
import sys
import smtplib
import datetime
from zoneinfo import ZoneInfo
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import pandas as pd
import yfinance as yf

CSV_PATH = "data_minervini/latest_candidates.csv"
ET_TZ = ZoneInfo("America/New_York")
KST_TZ = ZoneInfo("Asia/Seoul")


def should_run_now():
    """서머타임 자동 대응: schedule 실행 시 미국 동부 16시(장 마감 직후)에만 실행"""
    event_name = os.getenv("GITHUB_EVENT_NAME", "manual")
    now_et = datetime.datetime.now(ET_TZ)
    if event_name == "schedule" and now_et.hour not in (16, 17, 18):
        print(f"현재 ET {now_et.strftime('%H:%M')} - 장 마감 시간(16시)이 아니므로 건너뜁니다.")
        return False
    return True


def load_candidates(csv_path):
    """latest_candidates.csv에서 전일 추천 종목 로드 (최우선 후보 우선 정렬)"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"추천 종목 파일을 찾을 수 없습니다: {csv_path}")

    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="cp949")

    # 티커 컬럼 자동 탐색
    ticker_col = next(
        (c for c in df.columns if c.strip().lower() in ["ticker", "symbol", "티커", "종목코드"]),
        df.columns[0],
    )
    # 상태/등급 컬럼 자동 탐색
    status_col = next(
        (c for c in df.columns if c.strip().lower() in ["status", "grade", "stage", "상태", "등급"]),
        None,
    )

    candidates = []
    for _, row in df.iterrows():
        ticker = str(row[ticker_col]).strip().upper()
        if not ticker or ticker == "NAN":
            continue
        status = str(row[status_col]).strip() if status_col else "후보"
        is_priority = ("최우선" in status) or ("VCP" in status.upper())
        candidates.append({"ticker": ticker, "status": status, "is_priority": is_priority})

    # 최우선 후보를 앞으로 정렬 후 상위 10개 검토
    candidates.sort(key=lambda x: not x["is_priority"])
    return candidates[:10]


def get_market_summary():
    """S&P 500 및 나스닥 종가 흐름 확인 + 미국 휴장일 체크"""
    summary = {}
    latest_trade_date = None
    for name, sym in [("S&P 500", "^GSPC"), ("NASDAQ", "^IXIC")]:
        hist = yf.Ticker(sym).history(period="5d", interval="1d")
        if len(hist) >= 2:
            last_idx = hist.index[-1]
            latest_trade_date = last_idx.tz_convert(ET_TZ).date() if last_idx.tzinfo else last_idx.date()
            prev_c = float(hist["Close"].iloc[-2])
            curr_c = float(hist["Close"].iloc[-1])
            chg = (curr_c / prev_c - 1.0) * 100.0
            summary[name] = {"close": curr_c, "chg": chg}
    return summary, latest_trade_date


def analyze_stock(ticker, status):
    """개별 종목 장 마감 결과 및 실패 원인 진단"""
    hist = yf.Ticker(ticker).history(period="4mo", interval="1d")
    if hist.empty or len(hist) < 55:
        return None

    today = hist.iloc[-1]
    past = hist.iloc[:-1]

    prev_close = float(past["Close"].iloc[-1])
    open_p = float(today["Open"])
    high_p = float(today["High"])
    low_p = float(today["Low"])
    close_p = float(today["Close"])
    vol = float(today["Volume"])

    chg_pct = (close_p / prev_close - 1.0) * 100.0
    ma50 = float(hist["Close"].tail(50).mean())
    avg_vol_50 = float(past["Volume"].tail(50).mean())
    vol_pct = (vol / avg_vol_50 * 100.0) if avg_vol_50 > 0 else 0.0

    # 직전 15거래일 고점(피벗) 및 직전 10거래일 저점(VCP 하단)
    pivot = float(past["High"].tail(15).max())
    vcp_low = float(past["Low"].tail(10).min())

    candle_range = high_p - low_p
    upper_wick = (high_p - max(open_p, close_p)) / candle_range if candle_range > 0 else 0.0

    issues = []
    if close_p < ma50:
        issues.append("50일선 종가 이탈")
    if close_p < vcp_low:
        issues.append("VCP 직전 저점 이탈")
    if high_p >= pivot and close_p < pivot and upper_wick >= 0.4:
        issues.append("피벗 돌파 후 윗꼬리 매물 출회")
    if close_p >= pivot and vol_pct < 140:
        issues.append(f"돌파했으나 거래량 미달({vol_pct:.0f}% < 140%)")
    if close_p < pivot and vol_pct < 100:
        issues.append("기관 수급(거래량) 부재")
    if chg_pct <= -2.0 and vol_pct >= 120:
        issues.append("대량 거래량 동반 하락(투매)")

    # 다음 날 7시 교차검증 판정
    if close_p >= pivot and vol_pct >= 140 and close_p >= ma50:
        verdict = "✅ 돌파 성공 (추세 유지)"
        issue_text = "특이 문제 없음 (정상 돌파)"
    elif close_p < ma50 or (close_p < vcp_low):
        verdict = "❌ 7시 제외 (추세/패턴 훼손)"
        issue_text = ", ".join(issues)
    elif high_p >= pivot and close_p < pivot and upper_wick >= 0.4:
        verdict = "⚠️ 7시 주의 (가짜 돌파·윗꼬리)"
        issue_text = ", ".join(issues)
    elif close_p >= pivot * 0.985:
        verdict = "🟡 스쿼트·유지 (재돌파 관찰)"
        issue_text = ", ".join(issues) if issues else "피벗 부근 횡보(수축 지속)"
    else:
        verdict = "⏸️ 관망 (피벗 미도달)"
        issue_text = ", ".join(issues) if issues else "돌파 모멘텀 부족"

    return {
        "ticker": ticker,
        "status": status,
        "close": close_p,
        "chg_pct": chg_pct,
        "pivot": pivot,
        "vol_pct": vol_pct,
        "ma50": ma50,
        "issues": issue_text,
        "verdict": verdict,
        "raw_issues": issues,
    }


def build_html_report(results, market, trade_date):
    now_kst = datetime.datetime.now(KST_TZ).strftime("%Y-%m-%d %H:%M KST")
    sp = market.get("S&P 500", {"close": 0, "chg": 0})
    nq = market.get("NASDAQ", {"close": 0, "chg": 0})

    # 공통 문제점 요약 (7시 교차 검증 시 Gemini가 바로 참고할 핵심 포인트)
    lessons = []
    if sp["chg"] <= -0.7 or nq["chg"] <= -1.0:
        lessons.append(f"시장 지수 약세(S&P 500 {sp['chg']:+.2f}%, NASDAQ {nq['chg']:+.2f}%)로 개별 돌파 종목에도 하방 압력이 작용함 → 오늘 신규 후보 진입 기준 보수적 적용 필요.")
    else:
        lessons.append(f"시장 지수는 안정적(S&P 500 {sp['chg']:+.2f}%)이었으므로, 밀린 종목은 개별 수급·매물 문제로 해석해야 함.")

    low_vol_cnt = sum(1 for r in results if r["vol_pct"] < 140)
    wick_cnt = sum(1 for r in results if any("윗꼬리" in i for i in r["raw_issues"]))
    broken_list = [r["ticker"] for r in results if "❌" in r["verdict"]]
    squat_list = [r["ticker"] for r in results if "🟡" in r["verdict"]]
    success_list = [r["ticker"] for r in results if "✅" in r["verdict"]]

    if low_vol_cnt >= len(results) * 0.7:
        lessons.append(f"전체 {len(results)}개 중 {low_vol_cnt}개 종목이 50일 평균 대비 +40% 거래량 기준 미달 → 거래량 동반 없는 초반 반등 추격 금지.")
    if wick_cnt > 0:
        lessons.append(f"{wick_cnt}개 종목에서 피벗 돌파 후 윗꼬리 매물 출회 발생 → 본장 개장 직후 추격보다 안착 확인 필수.")
    if squat_list:
        lessons.append(f"7시 교차검증 유지(스쿼트·재돌파 후보): {', '.join(squat_list)}")
    if broken_list:
        lessons.append(f"7시 교차검증 제외 권고(추세 훼손): {', '.join(broken_list)}")
    if success_list:
        lessons.append(f"정상 돌파 완료 종목: {', '.join(success_list)}")

    lessons_html = "".join(f"<li style='margin-bottom:6px;'>{l}</li>" for l in lessons)

    rows_html = ""
    for r in results:
        bg = "#ffffff"
        if "✅" in r["verdict"]:
            bg = "#e6f4ea"
        elif "🟡" in r["verdict"]:
            bg = "#fef7e0"
        elif "❌" in r["verdict"] or "⚠️" in r["verdict"]:
            bg = "#fce8e6"

        rows_html += f"""
        <tr style="background-color:{bg};">
          <td style="padding:8px; border:1px solid #ddd; font-weight:bold;">{r['ticker']}</td>
          <td style="padding:8px; border:1px solid #ddd;">{r['status']}</td>
          <td style="padding:8px; border:1px solid #ddd;">${r['close']:.2f} ({r['chg_pct']:+.2f}%)</td>
          <td style="padding:8px; border:1px solid #ddd;">${r['pivot']:.2f}</td>
          <td style="padding:8px; border:1px solid #ddd;">{r['vol_pct']:.0f}%</td>
          <td style="padding:8px; border:1px solid #ddd;">{r['issues']}</td>
          <td style="padding:8px; border:1px solid #ddd; font-weight:bold;">{r['verdict']}</td>
        </tr>
        """

    return f"""
    <html>
    <body style="font-family: Arial, sans-serif; color:#202124; line-height:1.5;">
      <h2 style="color:#1a73e8; border-bottom:2px solid #1a73e8; padding-bottom:6px;">
        📊 미너비니 전일 추천 종목 장 마감 복기 ({trade_date} 마감)
      </h2>
      <p style="font-size:13px; color:#5f6368;">생성 시각: {now_kst}</p>

      <div style="background:#f8f9fa; padding:12px 16px; border-radius:6px; margin-bottom:16px;">
        <b>📈 미국 지수 마감:</b>
        S&amp;P 500 <b>{sp['close']:,.2f} ({sp['chg']:+.2f}%)</b> |
        NASDAQ <b>{nq['close']:,.2f} ({nq['chg']:+.2f}%)</b>
      </div>

      <div style="background:#fff8e1; border-left:4px solid #f9ab00; padding:12px 16px; margin-bottom:18px;">
        <h3 style="margin-top:0; color:#b06000;">🔍 오전 7시 교차 검증용 핵심 복기 포인트</h3>
        <ul style="margin:0; padding-left:20px;">{lessons_html}</ul>
      </div>

      <table style="border-collapse:collapse; width:100%; font-size:13px;">
        <thead>
          <tr style="background-color:#202124; color:#ffffff;">
            <th style="padding:8px; border:1px solid #ddd;">티커</th>
            <th style="padding:8px; border:1px solid #ddd;">전일 등급</th>
            <th style="padding:8px; border:1px solid #ddd;">종가 (등락)</th>
            <th style="padding:8px; border:1px solid #ddd;">피벗가</th>
            <th style="padding:8px; border:1px solid #ddd;">50일대비 거래량</th>
            <th style="padding:8px; border:1px solid #ddd;">문제점 진단</th>
            <th style="padding:8px; border:1px solid #ddd;">7시 대응 판정</th>
          </tr>
        </thead>
        <tbody>{rows_html}</tbody>
      </table>
    </body>
    </html>
    """


def send_email(subject, html_body):
    sender = os.environ["EMAIL_USER"]
    password = os.environ["EMAIL_PASS"]
    recipient = recipient = (os.getenv("EMAIL_TO") or "").strip() or sender

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, password)
        server.sendmail(sender, [recipient], msg.as_string())
    print("복기 브리핑 메일 발송 완료:", subject)


def main():
    if not should_run_now():
        return

    market, trade_date = get_market_summary()
    now_et_date = datetime.datetime.now(ET_TZ).date()
    event_name = os.getenv("GITHUB_EVENT_NAME", "manual")

    if event_name == "schedule" and trade_date != now_et_date:
        print(f"미국 휴장일({now_et_date})이므로 복기 메일을 건너뜁니다. (최근 거래일: {trade_date})")
        return

    candidates = load_candidates(CSV_PATH)
    results = []
    for c in candidates:
        res = analyze_stock(c["ticker"], c["status"])
        if res:
            results.append(res)

    if not results:
        print("분석 가능한 종목 데이터가 없습니다.")
        sys.exit(0)

    today_kst = datetime.datetime.now(KST_TZ).strftime("%Y-%m-%d")
    subject = f"[미너비니 장마감 복기] {today_kst} 전일 추천 종목 문제점 브리핑"
    html = build_html_report(results, market, trade_date)
    send_email(subject, html)


if __name__ == "__main__":
    main()
