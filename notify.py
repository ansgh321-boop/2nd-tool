import os
import sys
import time
import smtplib
import requests
import pandas as pd
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText


def send_telegram_with_retry(tg_token: str, tg_chat_id: str, tg_msg: str, max_retries: int = 3):
    url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
    payload = {"chat_id": tg_chat_id, "text": tg_msg[:4000]}

    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(
                url,
                json=payload,
                headers={"Connection": "close"},
                timeout=20,
            )
            print(f"텔레그램 발송 상태 (시도 {attempt}/{max_retries}): {resp.status_code}")
            if resp.ok:
                return True
            print(f"텔레그램 응답 오류: {resp.text}")
        except requests.RequestException as e:
            print(f"텔레그램 연결 오류 (시도 {attempt}/{max_retries}): {e}")

        if attempt < max_retries:
            wait_sec = attempt * 3
            print(f"{wait_sec}초 후 텔레그램 재전송 시도...")
            time.sleep(wait_sec)

    print("⚠️ 텔레그램 발송 최종 실패 (이메일 발송 및 CSV 커밋은 계속 진행합니다.)")
    return False


def send_email_with_retry(email_addr: str, email_pass: str, msg: MIMEMultipart, max_retries: int = 3):
    for attempt in range(1, max_retries + 1):
        try:
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as server:
                server.login(email_addr, email_pass)
                server.send_message(msg)
            print("이메일 발송 완료")
            return True
        except Exception as e:
            print(f"이메일 발송 오류 (시도 {attempt}/{max_retries}): {e}")
            if attempt < max_retries:
                time.sleep(attempt * 3)

    print("⚠️ 이메일 발송 최종 실패 (CSV 커밋은 계속 진행합니다.)")
    return False


def send_notifications(strategy_name: str, csv_path: str):
    if not os.path.exists(csv_path):
        print(f"파일이 없습니다: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    trade_date = df["Date"].iloc[0] if not df.empty and "Date" in df.columns else "오늘"

    # 1. 텔레그램 메시지 본문 구성
    if df.empty:
        tg_msg = f"📊 [{strategy_name}] ({trade_date})\n조건을 충족한 종목이 없습니다."
    else:
        has_confirmed = (
            "Status" in df.columns
            and df["Status"].astype(str).str.contains("매수 후보").any()
        )
        if "Disp20" in df.columns and not has_confirmed:
            header = f"📊 [{strategy_name}] ({trade_date}) - 매수 후보 0개 (핵심 TOP 과매도 근접 순)"
            show_df = df.head(10)
        else:
            header = f"📊 [{strategy_name}] ({trade_date}) - 총 {len(df)}종목"
            show_df = df.head(15)

        lines = [header + "\n"]
        for _, row in show_df.iterrows():
            ticker = row.get("Ticker", "")
            close = row.get("Close", row.get("Close(1차_50%)", ""))
            status = row.get("Status", "")
            if "Disp20" in df.columns:
                target = row.get("MA20(매도목표)", row.get("1차익절(20일선/+2%↑)", ""))
                stop = row.get("전량손절(총시드-10%)", row.get("Low(손절참고)", ""))
                extra = f"이격도:{row.get('Disp20')}% | 익절:${target} | 손절:${stop}"
            else:
                extra = f"RS:{row.get('RS_Rank')} | 고점대비:{row.get('From_52W_High(%)')}%"
            lines.append(f"• {ticker} (${close}) - {status}\n  └ {extra}")
        tg_msg = "\n".join(lines)

    # 텔레그램 발송 (실패해도 중단하지 않음)
    tg_token = os.environ.get("TELEGRAM_TOKEN")
    tg_chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if tg_token and tg_chat_id:
        send_telegram_with_retry(tg_token, tg_chat_id, tg_msg)

    # 2. 이메일(Gmail) 발송
    email_addr = os.environ.get("EMAIL_ADDRESS")
    email_pass = os.environ.get("EMAIL_PASSWORD")
    if email_addr and email_pass:
        msg = MIMEMultipart()
        msg["From"] = email_addr
        msg["To"] = email_addr
        msg["Subject"] = f"[S&P 500 알림] {strategy_name} ({trade_date})"

        if df.empty:
            html_body = f"<h3>[{strategy_name}] ({trade_date})</h3><p>조건을 충족한 종목이 없습니다.</p>"
        else:
            html_table = df.to_html(index=False, border=1, justify="center")
            html_body = f"""
            <h3>[{strategy_name}] ({trade_date}) 추천 종목 ({len(df)}개)</h3>
            {html_table}
            <p style="color:gray;font-size:12px;">* 상세 원본 CSV 파일이 첨부되어 있습니다.</p>
            """
        msg.attach(MIMEText(html_body, "html"))

        # CSV 파일 첨부 (text/csv 형식)
        try:
            with open(csv_path, "r", encoding="utf-8-sig") as f:
                csv_content = f.read()
        except UnicodeDecodeError:
            with open(csv_path, "r", encoding="cp949") as f:
                csv_content = f.read()

        part = MIMEText(csv_content, "csv", "utf-8")
        part.add_header("Content-Disposition", f"attachment; filename={os.path.basename(csv_path)}")
        msg.attach(part)

        send_email_with_retry(email_addr, email_pass, msg)


if __name__ == "__main__":
    send_notifications(sys.argv[1], sys.argv[2])
