import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import pandas as pd
import requests

CSV_PATH = "data_kospi/latest_candidates.csv"
SUMMARY_PATH = "data_kospi/daily_report_summary.txt"


def send_telegram(text: str):
    token = os.environ.get("TELEGRAM_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("텔레그램 Secrets 누락으로 발송 건너뜀")
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    # 텔레그램 4096자 제한 대응
    resp = requests.post(url, data={"chat_id": chat_id, "text": text[:4000]}, timeout=15)
    print(f"텔레그램 발송 상태: {resp.status_code}")


def send_email(subject: str, summary_text: str, df: pd.DataFrame):
    email_addr = os.environ.get("EMAIL_ADDRESS")
    email_pw = os.environ.get("EMAIL_PASSWORD")
    if not email_addr or not email_pw:
        print("이메일 Secrets 누락으로 발송 건너뜀")
        return

    table_html = df.to_html(index=False, border=1) if not df.empty else "<p>조건 충족 또는 근접 종목이 없습니다.</p>"
    html_body = f"""
    <html>
      <body style="font-family: Arial, sans-serif; font-size: 13px;">
        <pre style="background:#f6f8fa; padding:12px; border-radius:6px; white-space:pre-wrap;">{summary_text}</pre>
        <br/>
        {table_html}
      </body>
    </html>
    """

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = email_addr
    msg["To"] = email_addr
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(email_addr, email_pw)
        server.sendmail(email_addr, email_addr, msg.as_string())
    print("이메일 발송 완료")


def main():
    if not os.path.exists(CSV_PATH):
        print("코스피 결과 파일이 없습니다.")
        return

    df = pd.read_csv(CSV_PATH, dtype={"Code": str})
    summary_text = ""
    if os.path.exists(SUMMARY_PATH):
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            summary_text = f.read()

    trade_date = df["Date"].iloc[0] if not df.empty and "Date" in df.columns else ""
    subject = f"[코스피 알림] 3. 25일 이격도+MACD 반등 ({trade_date})"

    send_telegram(summary_text or subject)
    send_email(subject, summary_text, df)


if __name__ == "__main__":
    main()
