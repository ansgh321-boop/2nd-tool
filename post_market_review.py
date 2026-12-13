import datetime
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

CSV_PATH = "data_minervini/latest_candidates.csv"
ET_TZ = ZoneInfo("America/New_York")
KST_TZ = ZoneInfo("Asia/Seoul")


def should_run_now():
    """서머타임 자동 대응: schedule 실행 시 미국 동부 16시(장 마감 직후)에만 실행"""
    event_name = os.getenv("GITHUB_EVENT_NAME", "manual")
    now_et = datetime.datetime.now(ET_TZ)
    if event_name == "schedule" and now_et.hour != 16:
        print(f"현재 ET {now_et.strftime('%H:%M')} - 장 마감 시간(16시)이 아니므로 건너뜁니다.")
        return False
    return True


def load_candidates(csv_path):
    """latest_candidates.csv에서 전일 추천 종목 로드 (정밀VCP 최우선 정렬)"""
    if not os.path.exists(csv_path):
        return []

    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="cp949")

    if df.empty:
        return []

    ticker_col = next(
        (c for c in df.columns if c.strip().lower() in ["ticker", "symbol", "티커", "종목코드"]),
        df.columns[0],
    )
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
        is_strict = ("정밀VCP" in status) or ("★" in status)
        is_priority = is_strict or ("최우선" in status) or ("VCP" in status.upper())
        candidates.append({
            "ticker": ticker,
            "status": status,
            "rank": 0 if is_strict else (1 if is_priority else 2),
        })

    candidates.sort(key=lambda x: x["rank"])
    return candidates[:10]


def count_distribution_days(hist):
    """최근 25거래일 오닐식 분배일(거래량 증가 + -0.2% 이하 하락, 이후 +5% 반등 시 해소)"""
    if len(hist) < 26:
        return 0
    window = hist.tail(26)
    dist_days = 0
    for i in range(1, len(window)):
        c_prev = float(window["Close"].iloc[i - 1])
        c_curr = float(window["Close"].iloc[i])
        v_prev = float(window["Volume"].iloc[i - 1])
        v_curr = float(window["Volume"].iloc[i])
        if c_prev <= 0:
            continue
        chg = (c_curr / c_prev - 1.0) * 100.0
        if chg <= -0.2 and v_curr > v_prev:
            subsequent_high = (
                float(window["High"].iloc[i + 1:].max()) if i + 1 < len(window) else c_curr
            )
            if subsequent_high < c_curr * 1.05:
                dist_days += 1
    return dist_days


def get_market_signal():
    """SPY·QQQ 기반 시장 신호등(10·20 EMA + 25일 분배일) 및 최근 거래일 확인"""
    info = {}
    spy_hist = None
    latest_trade_date = datetime.datetime.now(ET_TZ).date()

    for sym in ["SPY", "QQQ"]:
        hist = yf.Ticker(sym).history(period="6mo", interval="1d")
        if len(hist) < 50:
            continue
        if sym == "SPY":
            spy_hist = hist
            last_idx = hist.index[-1]
            latest_trade_date = (
                last_idx.tz_convert(ET_TZ).date() if last_idx.tzinfo else last_idx.date()
            )
        close = float(hist["Close"].iloc[-1])
        prev = float(hist["Close"].iloc[-2])
        chg = (close / prev - 1.0) * 100.0
        ema10 = float(hist["Close"].ewm(span=10, adjust=False).mean().iloc[-1])
        ema20 = float(hist["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
        sma50 = float(hist["Close"].tail(50).mean())
        dist = count_distribution_days(hist)

        info[sym] = {
            "close": close,
            "chg": chg,
            "above_10": close >= ema10,
            "above_20": close >= ema20,
            "above_50": close >= sma50,
            "dist_days": dist,
        }

    spy = info.get("SPY", {"above_10": False, "above_20": False, "above_50": False, "dist_days": 0, "close": 0, "chg": 0})
    qqq = info.get("QQQ", {"above_10": False, "above_20": False, "above_50": False, "dist_days": 0, "close": 0, "chg": 0})
    max_dist = max(spy["dist_days"], qqq["dist_days"])

    if (not spy["above_20"] and not qqq["above_20"]) or max_dist >= 6:
        light = "🔴 방어 모드 (신규 매수 자제 · 현금 비중 확대)"
        bg, border = "#fce8e6", "#d93025"
        sizing_guide = "지수 20일선 이탈 또는 분배일 과다 → 원칙상 신규 돌파 진입 보류, 진입 시에도 비중 상한 10% 이하"
    elif (not spy["above_20"] or not qqq["above_20"]) or (not spy["above_10"] or not qqq["above_10"]) or max_dist >= 4:
        light = "🟡 주의 모드 (점진적 노출 · 비중 상한 12.5%로 절반 축소)"
        bg, border = "#fef7e0", "#f9ab00"
        sizing_guide = "단기 추세 둔화 또는 분배일 누적 → A+급 1~2종목만 선별, 종목당 상한 12.5% · 1회 리스크 0.5~0.75% 권장"
    else:
        light = "🟢 정상 공격 모드 (원칙 풀가동 · 비중 상한 25%)"
        bg, border = "#e6f4ea", "#188038"
        sizing_guide = "SPY·QQQ 모두 10·20 EMA 위 정배열 & 분배일 안정 → 리스크 1.0~1.25% · 비중 상한 20~25% 정상 적용"

    market_data = {
        "SPY": spy,
        "QQQ": qqq,
        "light": light,
        "bg": bg,
        "border": border,
        "sizing_guide": sizing_guide,
    }
    return market_data, spy_hist, latest_trade_date


def analyze_stock(ticker, status, spy_hist):
    """개별 종목 장 마감 결과 + 2026 실증 VCP 정밀 진단 (계단식 저점 이탈 · 박스 압축 · T-1 발사대기)"""
    hist = yf.Ticker(ticker).history(period="6mo", interval="1d")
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

    # ADR(20일)% 및 변동성 맞춤 권장 손절폭(3.5% ~ 8.0%)
    adr20 = float(((hist["High"] / hist["Low"]) - 1.0).tail(20).mean() * 100.0)
    rec_stop_pct = min(8.0, max(3.5, round(adr20 * 1.2, 1)))

    # 마감 완료봉 기준 T-1 정밀 VCP 지표 (내일 본장 감시용)
    box_high_10d = float(hist["High"].tail(10).max())
    box_low_10d = float(hist["Low"].tail(10).min())
    low_prev20d = float(hist["Low"].iloc[-30:-10].min())
    box_10d_pct = ((box_high_10d - box_low_10d) / close_p) * 100.0 if close_p > 0 else 99.0
    no_cascading_low = box_low_10d >= low_prev20d

    vol_5d_now = float(hist["Volume"].tail(5).mean())
    vol_50d_now = float(hist["Volume"].tail(50).mean())
    vol_5d_ratio = (vol_5d_now / vol_50d_now * 100.0) if vol_50d_now > 0 else 100.0
    t1_ready = (close_p >= ma50) and no_cascading_low and (box_10d_pct <= 8.5) and (vol_5d_ratio < 75.0)

    if not no_cascading_low:
        vcp_quality = f"❌저점이탈 ({box_10d_pct:.1f}%)"
    elif t1_ready:
        vcp_quality = f"🔥발사대기 ({box_10d_pct:.1f}%·거래{vol_5d_ratio:.0f}%)"
    elif box_10d_pct <= 10.0 and vol_5d_ratio < 85.0:
        vcp_quality = f"🟡수축중 ({box_10d_pct:.1f}%·거래{vol_5d_ratio:.0f}%)"
    else:
        vcp_quality = f"보통 ({box_10d_pct:.1f}%·거래{vol_5d_ratio:.0f}%)"

    # RS 라인(vs SPY) 60거래일 신고가 여부
    rs_badge = "-"
    if spy_hist is not None and not spy_hist.empty:
        aligned = pd.concat([hist["Close"], spy_hist["Close"]], axis=1, join="inner").dropna()
        if len(aligned) >= 20:
            rs_line = aligned.iloc[:, 0] / aligned.iloc[:, 1]
            if float(rs_line.iloc[-1]) >= float(rs_line.tail(60).max()) * 0.995:
                rs_badge = "🔥신고가"
            elif float(rs_line.iloc[-1]) >= float(rs_line.tail(20).max()) * 0.995:
                rs_badge = "상승"

    pivot = float(past["High"].tail(15).max())
    vcp_low = float(past["Low"].tail(10).min())

    candle_range = high_p - low_p
    upper_wick = (high_p - max(open_p, close_p)) / candle_range if candle_range > 0 else 0.0

    issues = []
    if close_p < ma50:
        issues.append("50일선 종가 이탈")
    if not no_cascading_low:
        issues.append("계단식 저점 이탈(실패율↑)")
    elif close_p < vcp_low:
        issues.append("VCP 직전 저점 이탈")
    if high_p >= pivot and close_p < pivot and upper_wick >= 0.4:
        issues.append("피벗 돌파 후 윗꼬리 매물 출회")
    if close_p >= pivot and vol_pct < 140:
        issues.append(f"돌파했으나 거래량 미달({vol_pct:.0f}% < 140%)")
    if close_p < pivot and vol_pct < 100 and not t1_ready:
        issues.append("기관 수급(거래량) 부재")
    if chg_pct <= -2.0 and vol_pct >= 120:
        issues.append("대량 거래량 동반 하락(투매)")

    if close_p >= pivot and vol_pct >= 140 and close_p >= ma50 and no_cascading_low:
        verdict = "✅ 돌파 성공 (추세 유지)"
        issue_text = "특이 문제 없음 (정상 돌파)"
    elif close_p < ma50 or close_p < vcp_low or (not no_cascading_low):
        verdict = "❌ 7시 제외 (추세/저점 훼손)"
        issue_text = ", ".join(issues)
    elif high_p >= pivot and close_p < pivot and upper_wick >= 0.4:
        verdict = "⚠️ 7시 주의 (가짜 돌파·윗꼬리)"
        issue_text = ", ".join(issues)
    elif t1_ready and close_p >= pivot * 0.97:
        verdict = "🔥 T-1 발사대기 (내일 15m ORH 감시)"
        issue_text = "박스 8.5%↓ + 거래량 75%↓ 초압축"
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
        "adr20": adr20,
        "rec_stop_pct": rec_stop_pct,
        "vcp_quality": vcp_quality,
        "t1_ready": t1_ready,
        "rs_badge": rs_badge,
        "issues": issue_text,
        "verdict": verdict,
        "raw_issues": issues,
    }


def build_html_report(results, market, trade_date):
    now_kst = datetime.datetime.now(KST_TZ).strftime("%Y-%m-%d %H:%M KST")
    spy = market["SPY"]
    qqq = market["QQQ"]

    def ema_tag(m):
        return f"10EMA {'▲' if m['above_10'] else '▼'} · 20EMA {'▲' if m['above_20'] else '▼'} · 분배일 {m['dist_days']}회"

    lessons = [f"<b>[시장 신호등]</b> {market['light']} — {market['sizing_guide']}"]

    if not results:
        lessons.append("전일 정밀 VCP 후보가 0개였습니다. 시장 신호등이 개선될 때까지 현금 비중을 유지하며 관망하세요.")
    else:
        low_vol_cnt = sum(1 for r in results if r["vol_pct"] < 140)
        wick_cnt = sum(1 for r in results if any("윗꼬리" in i for i in r["raw_issues"]))
        broken_list = [r["ticker"] for r in results if "❌" in r["verdict"]]
        t1_list = [r["ticker"] for r in results if "🔥 T-1" in r["verdict"]]
        squat_list = [r["ticker"] for r in results if "🟡" in r["verdict"]]
        success_list = [r["ticker"] for r in results if "✅" in r["verdict"]]
        rs_high_list = [r["ticker"] for r in results if "🔥" in r["rs_badge"]]

        if low_vol_cnt >= len(results) * 0.7:
            lessons.append(f"전체 {len(results)}개 중 {low_vol_cnt}개 종목이 50일 평균 대비 +40% 거래량 미달 → 거래량 없는 초반 반등 추격 금지.")
        if wick_cnt > 0:
            lessons.append(f"{wick_cnt}개 종목에서 피벗 돌파 후 윗꼬리 매물 출회 → 개장 후 15분 오프닝 레인지(ORH) 안착 확인 필수.")
        if t1_list:
            lessons.append(f"<b>🔥 내일 T-1 발사대기(박스 8.5%↓·거래량 75%↓):</b> {', '.join(t1_list)}")
        if rs_high_list:
            lessons.append(f"RS 라인(vs SPY) 60일 신고가 주도주: {', '.join(rs_high_list)}")
        if squat_list:
            lessons.append(f"7시 교차검증 유지(스쿼트·재돌파 후보): {', '.join(squat_list)}")
        if broken_list:
            lessons.append(f"7시 교차검증 제외 권고(추세·계단식 저점 훼손): {', '.join(broken_list)}")
        if success_list:
            lessons.append(f"정상 돌파 완료 종목: {', '.join(success_list)}")

    lessons_html = "".join(f"<li style='margin-bottom:6px;'>{l}</li>" for l in lessons)

    rows_html = ""
    for r in results:
        bg = "#ffffff"
        if "✅" in r["verdict"] or "🔥 T-1" in r["verdict"]:
            bg = "#e6f4ea"
        elif "🟡" in r["verdict"]:
            bg = "#fef7e0"
        elif "❌" in r["verdict"] or "⚠️" in r["verdict"]:
            bg = "#fce8e6"

        rows_html += f"""
        <tr style="background-color:{bg};">
          <td style="padding:8px; border:1px solid #ddd; font-weight:bold;">{r['ticker']}</td>
          <td style="padding:8px; border:1px solid #ddd;">${r['close']:.2f} ({r['chg_pct']:+.2f}%)</td>
          <td style="padding:8px; border:1px solid #ddd;">${r['pivot']:.2f}</td>
          <td style="padding:8px; border:1px solid #ddd;">{r['vol_pct']:.0f}%</td>
          <td style="padding:8px; border:1px solid #ddd;">{r['vcp_quality']}</td>
          <td style="padding:8px; border:1px solid #ddd;">{r['adr20']:.1f}% (-{r['rec_stop_pct']:.1f}%)</td>
          <td style="padding:8px; border:1px solid #ddd; text-align:center;">{r['rs_badge']}</td>
          <td style="padding:8px; border:1px solid #ddd;">{r['issues']}</td>
          <td style="padding:8px; border:1px solid #ddd; font-weight:bold;">{r['verdict']}</td>
        </tr>
        """

    if not rows_html:
        rows_html = '<tr><td colspan="9" style="padding:14px; text-align:center; color:#5f6368; border:1px solid #ddd;">전일 조건 충족 후보가 없습니다 (현금 방어 유지).</td></tr>'

    return f"""
    <html>
    <body style="font-family: Arial, sans-serif; color:#202124; line-height:1.5;">
      <h2 style="color:#1a73e8; border-bottom:2px solid #1a73e8; padding-bottom:6px;">
        📊 미너비니 장 마감 복기 v3 · 정밀 VCP &amp; 시장 신호등 ({trade_date} 마감)
      </h2>
      <p style="font-size:13px; color:#5f6368;">생성 시각: {now_kst}</p>

      <div style="background:{market['bg']}; border-left:5px solid {market['border']}; padding:12px 16px; border-radius:6px; margin-bottom:16px;">
        <div style="font-size:15px; font-weight:bold; margin-bottom:6px;">🚦 시장 신호등: {market['light']}</div>
        <div style="font-size:13px;">
          <b>SPY:</b> ${spy['close']:.2f} ({spy['chg']:+.2f}%) [{ema_tag(spy)}]<br>
          <b>QQQ:</b> ${qqq['close']:.2f} ({qqq['chg']:+.2f}%) [{ema_tag(qqq)}]
        </div>
        <div style="font-size:12px; color:#3c4043; margin-top:6px;">👉 {market['sizing_guide']}</div>
      </div>

      <div style="background:#f8f9fa; border-left:4px solid #1a73e8; padding:12px 16px; margin-bottom:18px;">
        <h3 style="margin-top:0; color:#1a73e8;">🔍 오전 7시 교차 검증용 핵심 복기 포인트</h3>
        <ul style="margin:0; padding-left:20px;">{lessons_html}</ul>
      </div>

      <table style="border-collapse:collapse; width:100%; font-size:13px;">
        <thead>
          <tr style="background-color:#202124; color:#ffffff;">
            <th style="padding:8px; border:1px solid #ddd;">티커</th>
            <th style="padding:8px; border:1px solid #ddd;">종가 (등락)</th>
            <th style="padding:8px; border:1px solid #ddd;">피벗(15일)</th>
            <th style="padding:8px; border:1px solid #ddd;">당일거래량</th>
            <th style="padding:8px; border:1px solid #ddd;">T-1 VCP품질</th>
            <th style="padding:8px; border:1px solid #ddd;">ADR(손절)</th>
            <th style="padding:8px; border:1px solid #ddd;">RS라인</th>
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
    recipient = (os.getenv("EMAIL_TO") or "").strip() or sender

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, password)
        server.sendmail(sender, [recipient], msg.as_string())
    print("복기 브리핑 v3 메일 발송 완료:", subject)


def main():
    if not should_run_now():
        return

    market, spy_hist, trade_date = get_market_signal()
    now_et_date = datetime.datetime.now(ET_TZ).date()
    event_name = os.getenv("GITHUB_EVENT_NAME", "manual")

    if event_name == "schedule" and trade_date != now_et_date:
        print(f"미국 휴장일({now_et_date})이므로 복기 메일을 건너뜁니다. (최근 거래일: {trade_date})")
        return

    candidates = load_candidates(CSV_PATH)
    results = []
    for c in candidates:
        res = analyze_stock(c["ticker"], c["status"], spy_hist)
        if res:
            results.append(res)

    today_kst = datetime.datetime.now(KST_TZ).strftime("%Y-%m-%d")
    light_icon = market["light"].split()[0]
    subject = f"[미너비니 장마감 복기 {light_icon}] {today_kst} 시장 신호등 및 정밀 VCP 브리핑"
    html = build_html_report(results, market, trade_date)
    send_email(subject, html)


if __name__ == "__main__":
    main()
