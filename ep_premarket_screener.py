import os
import re
import ssl
import sys
import time
import smtplib
import datetime
import requests
import pandas as pd
import numpy as np
import yfinance as yf
import xml.etree.ElementTree as ET
from io import StringIO
from zoneinfo import ZoneInfo
from urllib.parse import quote_plus
from email import encoders
from email.mime.base import MIMEBase
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# ==========================================
# 0. 프리마켓 EP 스크리너 핵심 기준 설정
# ==========================================
MIN_PRE_GAP_PCT = 10.0          # 최소 프리마켓 갭 상승률 (+10% 이상)
MIN_PRICE = 3.0                 # 최소 주가 ($3 이상 — 소외주 EP 포착 확대)
MIN_PRE_VOL = 50_000            # 최소 프리마켓 누적 거래량 (5만 주 이상, 호가 왜곡 제외)
MIN_PRE_DOLLAR_VOL = 1_000_000  # 최소 프리마켓 거래대금 ($100만 이상)
SMALL_MID_CAP_TOP_N = 500       # 중소형주 추가 스캔 개수

SEND_EMAIL_IF_EMPTY = True      # 0건일 때도 "EP 후보 없음" 확인 메일 발송 여부
CHUNK_SIZE = 120                # yfinance 5분봉 분할 다운로드 단위
TOP_N_CANDIDATES = 15           # 최대 출력 종목 수

ET_TZ = ZoneInfo("America/New_York")
KST_TZ = ZoneInfo("Asia/Seoul")

OFFERING_KEYWORDS = (
    "public offering", "secondary offering", "direct offering", "registered direct",
    "at-the-market", "atm offering", "shelf registration", "convertible notes",
    "convertible senior notes", "prices offering", "announces offering",
    "share offering", "equity offering", "stock offering", "dilution", "warrant"
)

NOISE_HEADLINE_PATTERNS = (
    "stock price, news", "quote & history", "stock quote price",
    "stock price and data", "latest stock news", "price and forecast"
)

CSV_COLUMNS = [
    "Ticker", "Pre_Price", "Prev_Close", "Pre_Gap(%)",
    "Pre_Vol", "Pre_vs_50D(%)", "Ret_3M(%)", "ADR_20(%)",
    "Chart_Fit", "Catalyst", "MA_Flag", "Offering_Flag", "News_Headline"
]

def clean_ticker(raw_symbol):
    if not isinstance(raw_symbol, str):
        return None
    sym = raw_symbol.strip().upper().replace(".", "-")
    if re.match(r"^[A-Z]{1,5}(-[A-Z])?$", sym):
        return sym
    return None

# ==========================================
# 1. 서머타임(DST) 자동 판별 가드
# ==========================================
def should_run_now():
    """
    GitHub Actions schedule 실행 시 미 동부시간 08:55 ~ 09:45 ET일 때만 실행.
    (동절기 23:15 KST / 서머타임 22:15 KST 자동 일치, 수동 실행은 항상 허용)
    """
    event_name = os.environ.get("GITHUB_EVENT_NAME", "").strip()
    now_et = datetime.datetime.now(ET_TZ)

    if event_name == "schedule":
        if now_et.weekday() >= 5:
            print(f"⏸️ 주말({now_et.strftime('%Y-%m-%d %H:%M ET')})이므로 종료합니다.")
            return False
        et_minutes = now_et.hour * 60 + now_et.minute
        if not (535 <= et_minutes <= 585):  # 08:55 ~ 09:45 ET
            print(f"⏸️ 서머타임 가드: 현재 {now_et.strftime('%H:%M ET')} (09:15 ET 슬롯 아님) -> 정상 스킵")
            return False
    return True

# ==========================================
# 2. 시장 신호등 + 기준 프리마켓 날짜 확인 (QQQ)
# ==========================================
def check_market_and_target_date():
    qqq_d = yf.download("QQQ", period="1y", progress=False, auto_adjust=True)
    if isinstance(qqq_d.columns, pd.MultiIndex):
        qqq_d.columns = qqq_d.columns.get_level_values(0)
    close = qqq_d["Close"].dropna()
    curr = float(close.iloc[-1])
    ma10 = float(close.rolling(10).mean().iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma200 = float(close.rolling(200).mean().iloc[-1])
    is_green = bool((ma10 > ma20) and (curr > ma200))

    qqq_5m = yf.download("QQQ", period="5d", interval="5m", prepost=True, progress=False, auto_adjust=True)
    if isinstance(qqq_5m.columns, pd.MultiIndex):
        qqq_5m.columns = qqq_5m.columns.get_level_values(0)
    qqq_5m = qqq_5m.dropna()

    if qqq_5m.index.tz is None:
        qqq_5m.index = qqq_5m.index.tz_localize("UTC").tz_convert(ET_TZ)
    else:
        qqq_5m.index = qqq_5m.index.tz_convert(ET_TZ)

    pre_bars = qqq_5m.between_time("04:00", "09:29")
    target_date = pre_bars.index[-1].date() if not pre_bars.empty else datetime.datetime.now(ET_TZ).date()

    return {
        "status": "🟢 매수 허용 (상승 추세)" if is_green else "🔴 매수 금지 (하락/조정장 - 현금 관망)",
        "is_green": is_green,
        "close": round(curr, 2),
        "ma10": round(ma10, 2),
        "ma20": round(ma20, 2),
        "ma200": round(ma200, 2),
        "target_date": target_date,
    }

# ==========================================
# 3. 스캔 유니버스 수집 (프리마켓 급등 API + 대형/중소형주)
# ==========================================
def fetch_nasdaq_premarket_movers():
    """1차: Nasdaq 프리마켓 급등·거래량 상위 종목 (유니버스 밖 돌발 소외주 포착용)"""
    url = "https://api.nasdaq.com/api/marketmovers?assetclass=stocks"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json, text/plain, */*",
        "Origin": "https://www.nasdaq.com",
        "Referer": "https://www.nasdaq.com/market-activity/pre-market",
    }
    found = set()
    try:
        res = requests.get(url, headers=headers, timeout=15)
        res.raise_for_status()
        data = res.json().get("data", {})
        pm = data.get("preMarket", {}) or data.get("PreMarket", {})
        for key in ("MostAdvanced", "MostActive"):
            rows = pm.get(key, {}).get("table", {}).get("rows", []) or []
            for r in rows:
                sym = clean_ticker(str(r.get("symbol", "")))
                if sym:
                    found.add(sym)
    except Exception as e:
        print(f"  [참고] Nasdaq 프리마켓 Movers 조회 생략: {e}")
    return found

def fetch_core_universe():
    """2차: S&P 500 + NASDAQ 100 + Nasdaq 중소형($3억~$150억) 핵심 유니버스"""
    headers = {"User-Agent": "Mozilla/5.0"}
    tickers = set()

    try:
        res = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers, timeout=15)
        df = pd.read_html(StringIO(res.text))[0]
        for s in df["Symbol"]:
            sym = clean_ticker(str(s))
            if sym:
                tickers.add(sym)
    except Exception as e:
        print(f"  S&P 500 수집 실패: {e}")

    try:
        res = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100", headers=headers, timeout=15)
        for t in pd.read_html(StringIO(res.text)):
            col = "Ticker" if "Ticker" in t.columns else ("Symbol" if "Symbol" in t.columns else None)
            if col:
                for s in t[col]:
                    sym = clean_ticker(str(s))
                    if sym:
                        tickers.add(sym)
                break
    except Exception as e:
        print(f"  NASDAQ 100 수집 실패: {e}")

    small_mid = set()
    try:
        api_url = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=6000&download=true"
        api_headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json, text/plain, */*",
            "Origin": "https://www.nasdaq.com",
            "Referer": "https://www.nasdaq.com/market-activity/stocks/screener",
        }
        res = requests.get(api_url, headers=api_headers, timeout=25)
        res.raise_for_status()
        rows = res.json().get("data", {}).get("rows", [])
        parsed = []
        for r in rows:
            sym = clean_ticker(str(r.get("symbol", "")))
            if not sym:
                continue
            try:
                mcap = float(str(r.get("marketCap", "")).replace(",", "").strip())
                price = float(str(r.get("lastsale", "")).replace("$", "").replace(",", "").strip())
            except ValueError:
                continue
            if 300_000_000 <= mcap <= 15_000_000_000 and price >= MIN_PRICE * 0.8:
                parsed.append((mcap, sym))
        parsed.sort(key=lambda x: x[0], reverse=True)
        for _, sym in parsed[:SMALL_MID_CAP_TOP_N]:
            small_mid.add(sym)
    except Exception as e:
        print(f"  Nasdaq API 실패({e}) -> S&P 400+600 우회")
        for url in (
            "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
            "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
        ):
            try:
                res = requests.get(url, headers=headers, timeout=15)
                df = pd.read_html(StringIO(res.text))[0]
                col = next((c for c in df.columns if "Symbol" in str(c) or "Ticker" in str(c)), None)
                if col:
                    for s in df[col]:
                        sym = clean_ticker(str(s))
                        if sym:
                            small_mid.add(sym)
            except Exception:
                continue

    pm_movers = fetch_nasdaq_premarket_movers()
    all_tickers = sorted(tickers | small_mid | pm_movers)
    print(f"스캔 대상 수집 완료 -> 핵심 유니버스: {len(tickers | small_mid)}개 + 프리마켓 Movers: {len(pm_movers)}개 (총 {len(all_tickers)}개)")
    return all_tickers

# ==========================================
# 4. 호재 촉매 · M&A · 유상증자(🚫증자주의) · 소외주 여부 정밀 검증
# ==========================================
def enrich_ep_candidate(row_dict, target_date):
    t = row_dict["Ticker"]
    ret_3m = np.nan
    adr_20 = np.nan
    pre_vs_50d = 0.0
    chart_fit = "확인필요"
    eps_tag = ""
    news_tags = []
    top_headline = "-"
    top_link = ""
    ma_flag = False
    offering_flag = False

    # 1) 일봉 컨텍스트
    try:
        df_d = yf.download(t, period="6mo", progress=False, auto_adjust=True)
        if isinstance(df_d.columns, pd.MultiIndex):
            df_d.columns = df_d.columns.get_level_values(0)
        df_d = df_d.dropna()
        if not df_d.empty and df_d.index[-1].date() == target_date:
            df_d = df_d.iloc[:-1]

        if len(df_d) >= 65:
            c = df_d["Close"]
            h = df_d["High"]
            l = df_d["Low"]
            v = df_d["Volume"]

            ret_3m = (float(c.iloc[-1]) / float(c.iloc[-64]) - 1) * 100
            adr_20 = float(((h.iloc[-20:] / l.iloc[-20:]) - 1).mean() * 100)
            avg_vol_50 = float(v.iloc[-50:].mean())
            if avg_vol_50 > 0:
                pre_vs_50d = (row_dict["Pre_Vol"] / avg_vol_50) * 100

            if ret_3m <= 25.0:
                chart_fit = "⭐이상적(소외/횡보)"
            elif ret_3m <= 50.0:
                chart_fit = "✅양호(추세초입)"
            else:
                chart_fit = "⚠️과열주의(소진갭?)"
    except Exception:
        pass

    # 2) yfinance 최근 어닝 서프라이즈 · 매출 성장률
    try:
        tk = yf.Ticker(t)
        parts = []
        try:
            ed = tk.earnings_dates
            if ed is not None and not ed.empty:
                surp_col = next((c for c in ed.columns if "Surprise" in str(c)), None)
                rep_col = next((c for c in ed.columns if "Reported" in str(c)), None)
                if surp_col and rep_col:
                    valid = ed[ed[rep_col].notna()]
                    if not valid.empty and pd.notna(valid[surp_col].iloc[0]):
                        val = float(valid[surp_col].iloc[0])
                        pct = val * 100 if abs(val) <= 2.5 else val
                        parts.append(f"EPS서프 {pct:+.1f}%")
        except Exception:
            pass

        try:
            rev_g = (tk.info or {}).get("revenueGrowth")
            if rev_g is not None and pd.notna(rev_g):
                parts.append(f"매출{float(rev_g)*100:+.0f}%")
        except Exception:
            pass
        eps_tag = " · ".join(parts)
    except Exception:
        pass

    # 3) Google News RSS (최근 7일 호재 · M&A · 유상증자 검색)
    try:
        query = (
            f'"{t}" (earnings OR guidance OR contract OR award OR FDA OR acquires OR buyout OR offering OR dilution OR surges OR jumps) '
            f'-quote -"stock price" -forecast -"price prediction" when:7d'
        )
        rss_url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
        res = requests.get(rss_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        if res.status_code == 200:
            root = ET.fromstring(res.content)
            items = root.findall(".//item")[:7]
            matched = set()
            for item in items:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                t_low = title.lower()

                if any(noise in t_low for noise in NOISE_HEADLINE_PATTERNS):
                    continue

                if top_headline == "-" and title:
                    top_headline = title[:90] + ("..." if len(title) > 90 else "")
                    top_link = link

                if any(k in t_low for k in OFFERING_KEYWORDS):
                    offering_flag = True
                    matched.add("🚫증자주의")
                if any(k in t_low for k in ("buyout", "all-cash", "to be acquired", "merger agreement", "takeover", "going private")):
                    ma_flag = True
                    matched.add("🚫M&A피인수")
                if any(k in t_low for k in ("beat", "beats", "surprise", "tops", "blowout", "earnings")):
                    matched.add("어닝서프")
                if any(k in t_low for k in ("raises guidance", "lifts outlook", "raises outlook", "boosts guidance")):
                    matched.add("가이던스↑")
                if any(k in t_low for k in ("contract", "award", "deal", "order", "partnership")):
                    matched.add("대형수주/계약")
                if any(k in t_low for k in ("fda", "approval", "phase 3", "trial")):
                    matched.add("FDA/임상")

            warn_tags = [k for k in ("🚫증자주의", "🚫M&A피인수") if k in matched]
            pos_tags = sorted([k for k in matched if k not in warn_tags])
            news_tags = warn_tags + pos_tags
    except Exception:
        pass

    tag_str = " / ".join(news_tags) if news_tags else "뉴스직접확인"
    catalyst_str = f"{eps_tag} | {tag_str}" if eps_tag else tag_str

    if ma_flag:
        final_fit = "🚫M&A제외권장"
    elif offering_flag:
        final_fit = "🚫증자주의(제외권장)"
    else:
        final_fit = chart_fit

    row_dict.update({
        "Pre_vs_50D(%)": round(pre_vs_50d, 1),
        "Ret_3M(%)": round(ret_3m, 1) if pd.notna(ret_3m) else np.nan,
        "ADR_20(%)": round(adr_20, 2) if pd.notna(adr_20) else np.nan,
        "Chart_Fit": final_fit,
        "Catalyst": catalyst_str,
        "MA_Flag": ma_flag,
        "Offering_Flag": offering_flag,
        "News_Headline": top_headline,
        "News_Link": top_link,
    })
    return row_dict

# ==========================================
# 5. 프리마켓 +10%↑ 갭상승 전수 스캔
# ==========================================
def scan_premarket_ep(tickers, target_date):
    total_chunks = (len(tickers) + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"기준 프리마켓 날짜: {target_date} | {len(tickers)}개 종목 스캔 시작 ({total_chunks}개 배치)...")

    hits = []
    for i in range(0, len(tickers), CHUNK_SIZE):
        chunk = tickers[i:i + CHUNK_SIZE]
        batch_no = i // CHUNK_SIZE + 1
        print(f"  [{batch_no}/{total_chunks}] {len(chunk)}개 종목 프리마켓 조회 중...")

        try:
            data = yf.download(
                chunk, period="5d", interval="5m", prepost=True,
                group_by="ticker", progress=False, auto_adjust=True, threads=True
            )
        except Exception as e:
            print(f"  배치 {batch_no} 조회 실패: {e}")
            continue

        is_multi = isinstance(data.columns, pd.MultiIndex)
        for t in chunk:
            try:
                if is_multi:
                    if t not in data.columns.get_level_values(0):
                        continue
                    df = data[t].dropna(subset=["Close"])
                else:
                    df = data.dropna(subset=["Close"])

                if df.empty:
                    continue

                if df.index.tz is None:
                    df.index = df.index.tz_localize("UTC").tz_convert(ET_TZ)
                else:
                    df.index = df.index.tz_convert(ET_TZ)

                pre_df = df[
                    (df.index.date == target_date) &
                    (df.index.time >= datetime.time(4, 0)) &
                    (df.index.time < datetime.time(9, 30))
                ]
                if pre_df.empty:
                    continue

                prev_rth = df[
                    (df.index.date < target_date) &
                    (df.index.time >= datetime.time(9, 30)) &
                    (df.index.time < datetime.time(16, 0))
                ]
                if prev_rth.empty:
                    continue

                prev_close = float(prev_rth["Close"].iloc[-1])
                pre_price = float(pre_df["Close"].iloc[-1])
                pre_vol = int(pre_df["Volume"].fillna(0).sum())
                pre_dollar_vol = pre_price * pre_vol

                if prev_close <= 0 or pre_price < MIN_PRICE:
                    continue

                gap_pct = (pre_price / prev_close - 1) * 100
                if gap_pct >= MIN_PRE_GAP_PCT and pre_vol >= MIN_PRE_VOL and pre_dollar_vol >= MIN_PRE_DOLLAR_VOL:
                    hits.append({
                        "Ticker": t,
                        "Pre_Price": round(pre_price, 2),
                        "Prev_Close": round(prev_close, 2),
                        "Pre_Gap(%)": round(gap_pct, 2),
                        "Pre_Vol": pre_vol,
                    })
            except Exception:
                continue

        if batch_no < total_chunks:
            time.sleep(1.0)

    if not hits:
        return pd.DataFrame(columns=CSV_COLUMNS)

    print(f"프리마켓 +{MIN_PRE_GAP_PCT:.0f}%↑ 1차 포착: {len(hits)}개 -> 호재·유상증자·차트 정밀 검증 중...")
    enriched = []
    for h in hits:
        enriched.append(enrich_ep_candidate(h, target_date))
        time.sleep(0.3)

    df_res = pd.DataFrame(enriched)
    # M&A·유상증자 의심 종목은 맨 아래로 배치
    df_res = df_res.sort_values(
        by=["MA_Flag", "Offering_Flag", "Pre_vs_50D(%)", "Pre_Gap(%)"],
        ascending=[True, True, False, False]
    ).head(TOP_N_CANDIDATES).reset_index(drop=True)

    return df_res

# ==========================================
# 6. 이메일 발송 (Gmail SMTP)
# ==========================================
def send_ep_email(now_kst_str, signal, df_ep, total_scanned, csv_path):
    sender = os.environ.get("EMAIL_ADDRESS", "").strip()
    password = os.environ.get("EMAIL_PASSWORD", "").strip()

    if not sender or not password:
        print("⚠️ EMAIL_ADDRESS 또는 EMAIL_PASSWORD 환경변수가 비어 있어 이메일 발송을 건너뜁니다.")
        return

    if not df_ep.empty:
        clean_mask = (~df_ep["MA_Flag"]) & (~df_ep["Offering_Flag"])
        valid_cnt = int(clean_mask.sum())
    else:
        clean_mask = pd.Series(dtype=bool)
        valid_cnt = 0

    if df_ep.empty and not SEND_EMAIL_IF_EMPTY:
        print("EP 후보 0건 — 설정에 따라 이메일 발송을 생략합니다.")
        return

    light_emoji = "🟢" if signal["is_green"] else "🔴"
    target_str = signal["target_date"].strftime("%Y-%m-%d")

    if valid_cnt > 0:
        top_tickers = ", ".join(df_ep[clean_mask]["Ticker"].head(3).tolist())
        subject = f"[프리마켓 EP {light_emoji}] {target_str} +10%↑ 갭상승 {valid_cnt}건 ({top_tickers})"
    else:
        subject = f"[프리마켓 EP {light_emoji}] {target_str} +10%↑ 갭상승 후보 없음 (관망)"

    banner_bg = "#e8f5e9" if signal["is_green"] else "#ffebee"
    banner_border = "#2e7d32" if signal["is_green"] else "#c62828"
    banner_msg = (
        "상승장 신호등 점등 — 23:35(서머타임 22:35) Colab v3 실행 후 첫 5분봉 고점 돌파 + U자 거래량 10x + 1.5 ADR 통과 시 진입"
        if signal["is_green"]
        else "경고: QQQ 매수 금지 구간입니다. 오늘 EP 후보는 실전 진입 대신 Colab에서 첫 5분봉·거래량 반응만 관찰하세요."
    )

    disp_cols = [
        "Ticker", "Pre_Price", "Pre_Gap(%)", "Pre_Vol",
        "Pre_vs_50D(%)", "Ret_3M(%)", "Chart_Fit", "Catalyst"
    ]

    if df_ep.empty:
        table_html = f"<p style='color:#555;'>기준 충족 종목 없음 (조건: 프리마켓 갭 +{MIN_PRE_GAP_PCT:.0f}%↑ · 주가 ${MIN_PRICE:.0f}↑ · 프리마켓 거래량 {MIN_PRE_VOL:,}주↑ · 대금 ${MIN_PRE_DOLLAR_VOL:,}↑)</p>"
        news_html = ""
        plain_table = "조건 충족 종목 없음"
    else:
        table_html = df_ep[disp_cols].to_html(index=False, border=0, classes="ep-table")
        plain_table = df_ep[disp_cols].to_string(index=False)

        news_items = []
        for _, row in df_ep.iterrows():
            hl = row.get("News_Headline", "-")
            link = row.get("News_Link", "")
            warn_style = "color:#b91c1c;" if (row.get("MA_Flag") or row.get("Offering_Flag")) else ""
            link_tag = f"<a href='{link}' style='color:#1d4ed8;text-decoration:none;'>{hl}</a>" if link else hl
            news_items.append(f"<li style='margin-bottom:6px;'><b style='{warn_style}'>{row['Ticker']}</b> (+{row['Pre_Gap(%)']}%) — {link_tag}</li>")
        news_html = (
            "<div class='news-box'>"
            "<div style='font-size:14px;font-weight:bold;margin-bottom:8px;'>📰 프리마켓 급등 호재 · 유상증자 뉴스 (최근 7일 · 시세페이지 제외)</div>"
            f"<ul style='margin:0;padding-left:18px;font-size:12.5px;'>{''.join(news_items)}</ul>"
            "</div>"
        )

    html_body = f"""
    <html>
    <head>
      <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Malgun Gothic', sans-serif; color: #222; line-height: 1.5; }}
        .box {{ background: {banner_bg}; border-left: 5px solid {banner_border}; padding: 14px 16px; border-radius: 6px; margin-bottom: 14px; }}
        .news-box {{ background: #f9fafb; border: 1px solid #e5e7eb; padding: 14px 16px; border-radius: 6px; margin-top: 16px; }}
        .meta {{ font-size: 12.5px; color: #374151; margin-bottom: 12px; }}
        .ep-table {{ border-collapse: collapse; width: 100%; font-size: 12px; }}
        .ep-table th {{ background-color: #111827; color: #ffffff; padding: 8px 7px; text-align: right; }}
        .ep-table th:first-child, .ep-table th:nth-child(7), .ep-table th:last-child {{ text-align: left; }}
        .ep-table td {{ border-bottom: 1px solid #e5e7eb; padding: 7px; text-align: right; }}
        .ep-table td:first-child {{ text-align: left; font-weight: bold; color: #111827; }}
        .ep-table td:nth-child(7), .ep-table td:last-child {{ text-align: left; color: #374151; }}
        .ep-table tr:nth-child(even) {{ background-color: #f9fafb; }}
        .footer {{ margin-top: 18px; font-size: 12px; color: #6b7280; border-top: 1px solid #e5e7eb; padding-top: 10px; }}
      </style>
    </head>
    <body>
      <h2>⚡ 쿨라메기 프리마켓 EP(에피소딕 피벗) 자동 스캔 v1.1 ({target_str})</h2>
      <div class="box">
        <div style="font-size: 15.5px; font-weight: bold; margin-bottom: 6px;">시장 신호등: {signal['status']}</div>
        <div style="font-size: 13px; margin-bottom: 8px;">
          <b>QQQ:</b> ${signal['close']} &nbsp;|&nbsp;
          <b>10일선:</b> ${signal['ma10']} &nbsp;|&nbsp;
          <b>20일선:</b> ${signal['ma20']} &nbsp;|&nbsp;
          <b>200일선:</b> ${signal['ma200']}
        </div>
        <div style="font-size: 13px; color: {banner_border}; font-weight: 600;">{banner_msg}</div>
      </div>

      <div class="meta">
        • <b>스캔 시각:</b> {now_kst_str} | <b>스캔 대상:</b> 총 {total_scanned}개 (주가 ${MIN_PRICE:.0f}↑ · 프리마켓 Movers + 대형/중소형주)<br>
        • <b>Colab 자동 연동:</b> <code>output/ep_candidates.csv</code> 자동 갱신 완료 (M&amp;A·유상증자 경고 종목 자동 제외)
      </div>

      <h3>🔥 프리마켓 +{MIN_PRE_GAP_PCT:.0f}%↑ 갭상승 후보 ({len(df_ep)}개 · M&amp;A/증자 제외 실질 {valid_cnt}개)</h3>
      {table_html}

      {news_html}

      <div class="footer">
        • <b>실전 EP 4관문:</b> ① 시장 신호등 🟢 ② 진짜 대형 호재(<b>🚫증자주의 · 🚫M&amp;A피인수 제외</b>) ③ 첫 5분봉 고점 돌파 ④ U자 예상 거래량 10x + 손절폭 1.5 ADR 이내<br>
        • <b>소형주 리스크 팁:</b> $3~$5 구간 종목은 호가 스프레드와 슬리피지를 감안해 1회 손실 한도를 계좌의 0.25~0.3%로 보수적으로 운용하세요.
      </div>
    </body>
    </html>
    """

    plain_text = (
        f"[프리마켓 EP 스캔 v1.1 | {target_str} | {now_kst_str}]\n"
        f"시장 신호등: {signal['status']}\n"
        f"QQQ: ${signal['close']} | 10일선: ${signal['ma10']} | 20일선: ${signal['ma20']} | 200일선: ${signal['ma200']}\n"
        f"{banner_msg}\n\n"
        f"[프리마켓 +{MIN_PRE_GAP_PCT:.0f}%↑ 후보 ({len(df_ep)}개 · 실질 {valid_cnt}개)]\n"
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
        print(f"✅ 프리마켓 EP 이메일 발송 완료: {sender}")
    except Exception as e:
        print(f"❌ 이메일 발송 실패: {e}")

def main():
    if not should_run_now():
        sys.exit(0)

    os.makedirs("output", exist_ok=True)
    now_kst_str = datetime.datetime.now(KST_TZ).strftime("%Y-%m-%d %H:%M KST")

    signal = check_market_and_target_date()
    tickers = fetch_core_universe()
    df_ep = scan_premarket_ep(tickers, signal["target_date"])

    # Colab 자동 연동용 CSV 저장 (M&A 피인수 · 유상증자 경고 종목 자동 제외)
    csv_path = "output/ep_candidates.csv"
    if df_ep.empty:
        pd.DataFrame(columns=CSV_COLUMNS).to_csv(csv_path, index=False, encoding="utf-8-sig")
    else:
        df_for_csv = df_ep[(~df_ep["MA_Flag"]) & (~df_ep["Offering_Flag"])].copy()
        save_cols = [c for c in CSV_COLUMNS if c in df_for_csv.columns]
        df_for_csv[save_cols].to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"\n=== 프리마켓 EP 스캔 완료 ({signal['target_date']}) | 후보 {len(df_ep)}개 ===")
    if not df_ep.empty:
        print(df_ep[["Ticker", "Pre_Price", "Pre_Gap(%)", "Pre_Vol", "Pre_vs_50D(%)", "Chart_Fit", "Catalyst"]].to_string(index=False))

    send_ep_email(now_kst_str, signal, df_ep, len(tickers), csv_path)

if __name__ == "__main__":
    main()
