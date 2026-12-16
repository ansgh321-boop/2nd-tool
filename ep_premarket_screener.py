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
# 0. 프리마켓 EP 스크리너 핵심 기준 설정 (v1.3)
# ==========================================
MIN_PRE_GAP_PCT = 10.0                  # 최종 프리마켓 갭 상승률 기준 (+10% 이상)
FIRST_PASS_GAP_PCT = 9.0                # 1차 포착 여유 기준 (+9%↑ -> 실시간 재검증)
MIN_PRICE = 3.0                         # 최소 주가 ($3 이상)

# 유동성·거래량 기준 (거래량 0 버그 방어 + 고가주 수량 왜곡 해소)
STRONG_PRE_DOLLAR_VOL = 2_000_000       # 프리마켓 단독 거래대금 $200만↑ 시 즉시 통과
MIN_PRE_DOLLAR_VOL = 500_000            # 일반 프리마켓 최소 거래대금 ($50만↑)
MIN_AVG_DAILY_DOLLAR_VOL = 5_000_000    # 평소 20일 평균 거래대금 최소 ($500만↑)
FALLBACK_DAILY_DOLLAR_VOL = 10_000_000  # API 거래량 미집계(0) 시 대체 유동성 기준 ($1,000만↑)

EXTRA_GROWTH_API_TOP_N = 300            # S&P1500 외 신규 IPO·성장주 추가 스캔 개수
SEND_EMAIL_IF_EMPTY = True              # 0건일 때도 확인 메일 발송 여부
CHUNK_SIZE = 150                        # yfinance 5분봉 분할 다운로드 단위
TOP_N_CANDIDATES = 15                   # 최대 출력 종목 수

ET_TZ = ZoneInfo("America/New_York")
KST_TZ = ZoneInfo("Asia/Seoul")

NASDAQ_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/market-activity/pre-market",
}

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
    "Pre_Vol", "Vol_Source", "Pre_vs_50D(%)", "Ret_3M(%)",
    "ADR_20(%)", "Chart_Fit", "Catalyst", "MA_Flag", "Offering_Flag", "News_Headline"
]

def clean_ticker(raw_symbol):
    if not isinstance(raw_symbol, str):
        return None
    sym = raw_symbol.strip().upper().replace(".", "-")
    if re.match(r"^[A-Z]{1,5}(-[A-Z])?$", sym):
        return sym
    return None

def parse_num(val):
    """'$278.15', '+16.95%', '142,350', '1.2M', '250K' 등을 안전하게 float 변환"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip().upper()
    if not s or s in {"N/A", "--", "NAN", "NONE", "-"}:
        return None
    s = s.replace("$", "").replace("%", "").replace(",", "").replace("+", "").strip()
    mult = 1.0
    if s.endswith("B"):
        mult, s = 1e9, s[:-1]
    elif s.endswith("M"):
        mult, s = 1e6, s[:-1]
    elif s.endswith("K"):
        mult, s = 1e3, s[:-1]
    try:
        return float(s) * mult
    except ValueError:
        return None

# ==========================================
# 1. 서머타임(DST) 자동 판별 가드 (크론 지연 허용)
# ==========================================
def should_run_now():
    """
    GitHub Actions schedule 실행 시 미 동부시간 08:50 ~ 09:55 ET 구간만 실행.
    (동절기 23:15 KST / 서머타임 22:15 KST 자동 일치, 수동 실행은 항상 허용)
    """
    event_name = os.environ.get("GITHUB_EVENT_NAME", "").strip()
    now_et = datetime.datetime.now(ET_TZ)

    if event_name == "schedule":
        if now_et.weekday() >= 5:
            print(f"⏸️ 주말({now_et.strftime('%Y-%m-%d %H:%M ET')})이므로 종료합니다.")
            return False
        et_minutes = now_et.hour * 60 + now_et.minute
        if not (530 <= et_minutes <= 595):  # 08:50 ~ 09:55 ET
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
# 3. 스캔 유니버스 수집 (S&P 1500 + NDX 100 + 프리마켓 Movers + 신규 성장주)
# ==========================================
def fetch_nasdaq_premarket_movers():
    """Nasdaq 프리마켓 급등·거래량 상위 종목 (실제 프리마켓 가격·등락률·거래량 동시 수집)"""
    url = "https://api.nasdaq.com/api/marketmovers?assetclass=stocks"
    movers_meta = {}
    try:
        res = requests.get(url, headers=NASDAQ_HEADERS, timeout=15)
        res.raise_for_status()
        data = res.json().get("data", {}) or {}
        pm = data.get("preMarket") or data.get("PreMarket") or {}
        for key in ("MostAdvanced", "MostActive"):
            rows = (pm.get(key, {}) or {}).get("table", {}).get("rows", []) or []
            for r in rows:
                sym = clean_ticker(str(r.get("symbol", "")))
                if not sym:
                    continue
                price = parse_num(r.get("lastSalePrice"))
                pct = parse_num(r.get("percentageChange") or r.get("change"))
                vol = parse_num(r.get("volume")) or 0.0
                prev_info = movers_meta.get(sym, {})
                movers_meta[sym] = {
                    "price": price if price else prev_info.get("price"),
                    "gap_pct": pct if pct is not None else prev_info.get("gap_pct"),
                    "vol": int(max(vol, prev_info.get("vol", 0))),
                }
    except Exception as e:
        print(f"  [참고] Nasdaq 프리마켓 Movers 조회 생략: {e}")
    return movers_meta

def fetch_wiki_index_tickers(url):
    headers = {"User-Agent": "Mozilla/5.0"}
    found = set()
    try:
        res = requests.get(url, headers=headers, timeout=15)
        res.raise_for_status()
        for df in pd.read_html(StringIO(res.text)):
            col = next((c for c in df.columns if str(c).strip() in {"Symbol", "Ticker"}), None)
            if col:
                for s in df[col]:
                    sym = clean_ticker(str(s))
                    if sym:
                        found.add(sym)
                break
    except Exception as e:
        print(f"  위키 수집 일부 실패({url}): {e}")
    return found

def fetch_core_universe():
    """S&P 500 + NASDAQ 100 + S&P MidCap 400 + S&P SmallCap 600 + 신규 성장주 + 프리마켓 Movers"""
    sp500 = fetch_wiki_index_tickers("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
    ndx100 = fetch_wiki_index_tickers("https://en.wikipedia.org/wiki/Nasdaq-100")
    sp400 = fetch_wiki_index_tickers("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies")
    sp600 = fetch_wiki_index_tickers("https://en.wikipedia.org/wiki/List_of_S%26P_600_companies")

    core = sp500 | ndx100 | sp400 | sp600

    extra_growth = set()
    try:
        api_url = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=6000&download=true"
        res = requests.get(api_url, headers=NASDAQ_HEADERS, timeout=25)
        res.raise_for_status()
        rows = res.json().get("data", {}).get("rows", []) or []
        parsed = []
        for r in rows:
            sym = clean_ticker(str(r.get("symbol", "")))
            if not sym or sym in core:
                continue
            mcap = parse_num(r.get("marketCap"))
            price = parse_num(r.get("lastsale"))
            vol = parse_num(r.get("volume")) or 0.0
            if mcap and price and (300_000_000 <= mcap <= 25_000_000_000) and price >= MIN_PRICE:
                parsed.append((vol * price, sym))
        parsed.sort(key=lambda x: x[0], reverse=True)
        for _, sym in parsed[:EXTRA_GROWTH_API_TOP_N]:
            extra_growth.add(sym)
    except Exception as e:
        print(f"  [참고] 추가 성장주 API 생략: {e}")

    pm_movers_meta = fetch_nasdaq_premarket_movers()
    all_tickers = sorted(core | extra_growth | set(pm_movers_meta.keys()))
    print(
        f"스캔 대상 수집 완료 -> S&P1500+NDX: {len(core)}개 | 신규성장주: {len(extra_growth)}개 | "
        f"프리마켓 Movers: {len(pm_movers_meta)}개 (총 {len(all_tickers)}개)"
    )
    return all_tickers, pm_movers_meta

# ==========================================
# 4. 실시간 프리마켓 가격 · 실제 거래량 4단계 정밀 조회 (primaryData 정정 + 덮어쓰기 가드)
# ==========================================
def is_stale_prev_close(candidate_price, prev_close, fallback_price):
    """API 가격이 전일 종가(±1% 이내)인데 1차 5분봉에서 이미 +9%↑ 급등이 확인된 경우 오인 덮어쓰기 차단"""
    if prev_close <= 0 or candidate_price is None:
        return True
    fallback_gap = (fallback_price / prev_close - 1.0) * 100.0
    cand_diff = abs(candidate_price / prev_close - 1.0) * 100.0
    return (fallback_gap >= FIRST_PASS_GAP_PCT) and (cand_diff < 1.0)

def fetch_live_premarket_quote(ticker, fallback_price, prev_close, yf_5m_vol, target_date, pm_movers_meta):
    """
    1차 포착 종목의 실시간 프리마켓 가격·거래량을 4단계로 정밀 조회.
    [v1.3 수정] Pre-Market 중 Nasdaq /info는 primaryData가 실시간 프리마켓, secondaryData가 전일 종가임.
    """
    best_price = fallback_price
    best_vol = int(yf_5m_vol or 0)
    vol_source = "5분봉" if best_vol > 0 else "미집계"
    nasdaq_sym = ticker.replace("-", ".")

    # [1단계] Nasdaq Extended-Trading 전용 API (프리마켓 전용 엔드포인트)
    try:
        ext_url = f"https://api.nasdaq.com/api/quote/{nasdaq_sym}/extended-trading?assetclass=stocks&markettype=pre"
        res = requests.get(ext_url, headers=NASDAQ_HEADERS, timeout=8)
        if res.status_code == 200:
            data = res.json().get("data", {}) or {}
            stats = data.get("extendedTradingStats") or {}
            p = parse_num(data.get("lastSalePrice"))
            v = parse_num(data.get("volume") or data.get("totalVolume") or stats.get("shareVolume"))
            if p and p >= MIN_PRICE and not is_stale_prev_close(p, prev_close, fallback_price):
                best_price = p
            if v and int(v) > best_vol:
                best_vol = int(v)
                vol_source = "Nasdaq확장"
    except Exception:
        pass

    # [2단계] Nasdaq Quote Info API (marketStatus == "Pre-Market"일 때 primaryData가 프리마켓!)
    try:
        info_url = f"https://api.nasdaq.com/api/quote/{nasdaq_sym}/info?assetclass=stocks"
        res = requests.get(info_url, headers=NASDAQ_HEADERS, timeout=8)
        if res.status_code == 200:
            data = res.json().get("data", {}) or {}
            m_status = str(data.get("marketStatus", "")).lower()
            pri = data.get("primaryData") or {}
            sec = data.get("secondaryData") or {}

            pre_block = None
            if "pre" in m_status and pri:
                pre_block = pri
                # 프리마켓 중 secondaryData가 전일 종가 보정용으로 유용
                if prev_close <= 0 and sec.get("lastSalePrice"):
                    p_prev = parse_num(sec.get("lastSalePrice"))
                    if p_prev:
                        prev_close = p_prev
            elif "pre" in str(sec.get("marketIndicator", "")).lower():
                pre_block = sec

            if pre_block:
                p = parse_num(pre_block.get("lastSalePrice"))
                v = parse_num(pre_block.get("volume"))
                if p and p >= MIN_PRICE and not is_stale_prev_close(p, prev_close, fallback_price):
                    best_price = p
                if v and int(v) > best_vol:
                    best_vol = int(v)
                    vol_source = "Nasdaq실시간"
    except Exception:
        pass

    # [3단계] Nasdaq Movers 캐시 확인
    mv = pm_movers_meta.get(ticker)
    if mv:
        if mv.get("vol", 0) > best_vol:
            best_vol = int(mv["vol"])
            vol_source = "NasdaqMovers"
        p_mv = mv.get("price")
        if p_mv and p_mv >= MIN_PRICE and not is_stale_prev_close(p_mv, prev_close, fallback_price):
            if best_price == fallback_price:
                best_price = float(p_mv)

    # [4단계] Yahoo Finance Ticker.info (preMarketPrice / preMarketVolume) + 1분봉 폴백
    tk_info = {}
    try:
        tk = yf.Ticker(ticker)
        tk_info = tk.info or {}
        pm_p = parse_num(tk_info.get("preMarketPrice"))
        pm_v = parse_num(tk_info.get("preMarketVolume"))
        y_prev = parse_num(tk_info.get("regularMarketPreviousClose") or tk_info.get("previousClose"))

        if y_prev and prev_close <= 0:
            prev_close = y_prev
        if pm_p and pm_p >= MIN_PRICE and not is_stale_prev_close(pm_p, prev_close, fallback_price):
            if best_price == fallback_price:
                best_price = pm_p
        if pm_v and int(pm_v) > best_vol:
            best_vol = int(pm_v)
            vol_source = "Yahoo실시간"
    except Exception:
        pass

    if best_vol == 0:
        try:
            df_1m = yf.download(ticker, period="1d", interval="1m", prepost=True, progress=False, auto_adjust=True)
            if isinstance(df_1m.columns, pd.MultiIndex):
                df_1m.columns = df_1m.columns.get_level_values(0)
            if not df_1m.empty:
                if df_1m.index.tz is None:
                    df_1m.index = df_1m.index.tz_localize("UTC").tz_convert(ET_TZ)
                else:
                    df_1m.index = df_1m.index.tz_convert(ET_TZ)
                pre_1m = df_1m[
                    (df_1m.index.date == target_date) &
                    (df_1m.index.time >= datetime.time(4, 0)) &
                    (df_1m.index.time < datetime.time(9, 30))
                ]
                if not pre_1m.empty:
                    v_1m = int(pre_1m["Volume"].fillna(0).sum())
                    if v_1m > best_vol:
                        best_vol = v_1m
                        vol_source = "Yahoo1분봉"
        except Exception:
            pass

    return best_price, prev_close, best_vol, vol_source, tk_info

# ==========================================
# 5. 호재 촉매 · M&A · 유상증자 · 유동성 최종 검증
# ==========================================
def enrich_and_validate_ep(hit, target_date, pm_movers_meta):
    t = hit["Ticker"]
    pre_price, prev_close, pre_vol, vol_source, tk_info = fetch_live_premarket_quote(
        t, hit["Pre_Price"], hit["Prev_Close"], hit["Pre_Vol_5m"], target_date, pm_movers_meta
    )

    if prev_close <= 0 or pre_price < MIN_PRICE:
        return None, f"{t}(가격/종가미달:${pre_price:.2f})"

    gap_pct = (pre_price / prev_close - 1) * 100
    if gap_pct < MIN_PRE_GAP_PCT:
        return None, f"{t}(재검증갭미달:{gap_pct:+.1f}%)"

    # 일봉 컨텍스트
    ret_3m = np.nan
    adr_20 = np.nan
    avg_vol_50 = 0.0
    avg_dollar_vol_20 = 0.0
    chart_fit = "확인필요"

    try:
        df_d = yf.download(t, period="6mo", progress=False, auto_adjust=True)
        if isinstance(df_d.columns, pd.MultiIndex):
            df_d.columns = df_d.columns.get_level_values(0)
        df_d = df_d.dropna()
        if not df_d.empty and df_d.index[-1].date() == target_date:
            df_d = df_d.iloc[:-1]

        if len(df_d) >= 20:
            c, h, l, v = df_d["Close"], df_d["High"], df_d["Low"], df_d["Volume"]
            avg_dollar_vol_20 = float((c.iloc[-20:] * v.iloc[-20:]).mean())
            adr_20 = float(((h.iloc[-20:] / l.iloc[-20:]) - 1).mean() * 100)
            avg_vol_50 = float(v.iloc[-50:].mean()) if len(df_d) >= 50 else float(v.mean())

        if len(df_d) >= 65:
            ret_3m = (float(df_d["Close"].iloc[-1]) / float(df_d["Close"].iloc[-64]) - 1) * 100
            if ret_3m <= 25.0:
                chart_fit = "⭐이상적(소외/횡보)"
            elif ret_3m <= 50.0:
                chart_fit = "✅양호(추세초입)"
            else:
                chart_fit = "⚠️과열주의(소진갭?)"
    except Exception:
        pass

    # 유동성 검증 (거래량 0 버그 방어 + 고가주 수량 왜곡 해소)
    pre_dollar_vol = pre_price * pre_vol
    if pre_vol > 0:
        is_liquid = (
            (pre_dollar_vol >= STRONG_PRE_DOLLAR_VOL) or
            (pre_dollar_vol >= MIN_PRE_DOLLAR_VOL and avg_dollar_vol_20 >= MIN_AVG_DAILY_DOLLAR_VOL) or
            (pre_vol >= 50_000 and pre_dollar_vol >= MIN_PRE_DOLLAR_VOL)
        )
    else:
        is_liquid = (avg_dollar_vol_20 >= FALLBACK_DAILY_DOLLAR_VOL)
        if is_liquid:
            vol_source = "미집계(일봉통과)"

    if not is_liquid:
        return None, f"{t}(유동성미달:PM${pre_dollar_vol/1e6:.2f}M/일${avg_dollar_vol_20/1e6:.1f}M)"

    pre_vs_50d = round((pre_vol / avg_vol_50) * 100, 1) if (pre_vol > 0 and avg_vol_50 > 0) else 0.0

    # 어닝 서프라이즈 · 매출 성장률
    eps_tag = ""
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

        rev_g = tk_info.get("revenueGrowth")
        if rev_g is not None and pd.notna(rev_g):
            parts.append(f"매출{float(rev_g)*100:+.0f}%")
        eps_tag = " · ".join(parts)
    except Exception:
        pass

    # Google News RSS (최근 7일 호재 · M&A · 유상증자 검색)
    news_tags = []
    top_headline = "-"
    top_link = ""
    ma_flag = False
    offering_flag = False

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

    return {
        "Ticker": t,
        "Pre_Price": round(pre_price, 2),
        "Prev_Close": round(prev_close, 2),
        "Pre_Gap(%)": round(gap_pct, 2),
        "Pre_Vol": int(pre_vol),
        "Pre_Vol_Disp": f"{int(pre_vol):,}" if pre_vol > 0 else "미집계(일봉통과)",
        "Vol_Source": vol_source,
        "Pre_vs_50D(%)": pre_vs_50d,
        "Ret_3M(%)": round(ret_3m, 1) if pd.notna(ret_3m) else np.nan,
        "ADR_20(%)": round(adr_20, 2) if pd.notna(adr_20) else np.nan,
        "Chart_Fit": final_fit,
        "Catalyst": catalyst_str,
        "MA_Flag": ma_flag,
        "Offering_Flag": offering_flag,
        "News_Headline": top_headline,
        "News_Link": top_link,
    }, None

# ==========================================
# 6. 프리마켓 갭상승 전수 스캔 (진단 로그 포함)
# ==========================================
def scan_premarket_ep(tickers, target_date, pm_movers_meta):
    total_chunks = (len(tickers) + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"기준 프리마켓 날짜: {target_date} | {len(tickers)}개 종목 스캔 시작 ({total_chunks}개 배치)...")

    hits_map = {}

    # 1차-A: Nasdaq 프리마켓 Movers 중 +9%↑ 종목 우선 등록
    for sym, mv in pm_movers_meta.items():
        p = mv.get("price") or 0.0
        g = mv.get("gap_pct")
        if p >= MIN_PRICE and g is not None and g >= FIRST_PASS_GAP_PCT:
            est_prev = p / (1.0 + g / 100.0) if (1.0 + g / 100.0) > 0 else 0.0
            hits_map[sym] = {
                "Ticker": sym,
                "Pre_Price": p,
                "Prev_Close": est_prev,
                "Pre_Gap(%)": g,
                "Pre_Vol_5m": int(mv.get("vol", 0)),
            }

    # 1차-B: 전체 유니버스 yfinance 프리마켓 5분봉 가격 스캔
    for i in range(0, len(tickers), CHUNK_SIZE):
        chunk = tickers[i:i + CHUNK_SIZE]
        batch_no = i // CHUNK_SIZE + 1
        print(f"  [{batch_no}/{total_chunks}] {len(chunk)}개 종목 프리마켓 스캔 중...")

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
                pre_vol_5m = int(pre_df["Volume"].fillna(0).sum())

                if prev_close <= 0 or pre_price < MIN_PRICE:
                    continue

                gap_pct = (pre_price / prev_close - 1) * 100
                if gap_pct >= FIRST_PASS_GAP_PCT:
                    hits_map[t] = {
                        "Ticker": t,
                        "Pre_Price": pre_price,
                        "Prev_Close": prev_close,
                        "Pre_Gap(%)": gap_pct,
                        "Pre_Vol_5m": max(pre_vol_5m, hits_map.get(t, {}).get("Pre_Vol_5m", 0)),
                    }
            except Exception:
                continue

        if batch_no < total_chunks:
            time.sleep(0.8)

    diag = {
        "first_pass_count": len(hits_map),
        "first_pass_tickers": sorted(list(hits_map.keys()))[:12],
        "dropped": [],
    }

    if not hits_map:
        return pd.DataFrame(columns=CSV_COLUMNS), diag

    print(f"1차 갭상승(+{FIRST_PASS_GAP_PCT:.0f}%↑) 포착: {len(hits_map)}개 ({', '.join(diag['first_pass_tickers'])}) -> 정밀 검증 중...")
    validated = []
    for h in hits_map.values():
        res_row, drop_reason = enrich_and_validate_ep(h, target_date, pm_movers_meta)
        if res_row is not None:
            validated.append(res_row)
        elif drop_reason:
            diag["dropped"].append(drop_reason)
        time.sleep(0.25)

    if not validated:
        return pd.DataFrame(columns=CSV_COLUMNS), diag

    df_res = pd.DataFrame(validated)
    df_res = df_res.sort_values(
        by=["MA_Flag", "Offering_Flag", "Pre_Gap(%)", "Pre_vs_50D(%)"],
        ascending=[True, True, False, False]
    ).head(TOP_N_CANDIDATES).reset_index(drop=True)

    return df_res, diag

# ==========================================
# 7. 이메일 발송 (Gmail SMTP · text/csv 첨부 + 진단 로그)
# ==========================================
def send_ep_email(now_kst_str, signal, df_ep, total_scanned, diag, csv_path):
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

    fp_str = ", ".join(diag["first_pass_tickers"]) if diag["first_pass_tickers"] else "없음"
    drop_str = ", ".join(diag["dropped"][:6]) if diag["dropped"] else "없음"

    disp_cols = [
        "Ticker", "Pre_Price", "Pre_Gap(%)", "Pre_Vol_Disp", "Vol_Source",
        "Pre_vs_50D(%)", "Ret_3M(%)", "Chart_Fit", "Catalyst"
    ]

    if df_ep.empty:
        table_html = f"<p style='color:#555;'>기준 충족 종목 없음 (조건: 프리마켓 갭 +{MIN_PRE_GAP_PCT:.0f}%↑ · 주가 ${MIN_PRICE:.0f}↑ · 유동성 기준 충족)</p>"
        news_html = ""
        plain_table = "조건 충족 종목 없음"
    else:
        renamed = df_ep[disp_cols].rename(columns={"Pre_Vol_Disp": "Pre_Vol"})
        table_html = renamed.to_html(index=False, border=0, classes="ep-table")
        plain_table = renamed.to_string(index=False)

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
        .ep-table th {{ background-color: #111827; color: #ffffff; padding: 8px 6px; text-align: right; }}
        .ep-table th:first-child, .ep-table th:nth-child(5), .ep-table th:nth-child(8), .ep-table th:last-child {{ text-align: left; }}
        .ep-table td {{ border-bottom: 1px solid #e5e7eb; padding: 7px 6px; text-align: right; }}
        .ep-table td:first-child {{ text-align: left; font-weight: bold; color: #111827; }}
        .ep-table td:nth-child(5), .ep-table td:nth-child(8), .ep-table td:last-child {{ text-align: left; color: #374151; }}
        .ep-table tr:nth-child(even) {{ background-color: #f9fafb; }}
        .footer {{ margin-top: 18px; font-size: 12px; color: #6b7280; border-top: 1px solid #e5e7eb; padding-top: 10px; }}
      </style>
    </head>
    <body>
      <h2>⚡ 쿨라메기 프리마켓 EP(에피소딕 피벗) 자동 스캔 v1.3 ({target_str})</h2>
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
        • <b>스캔 시각:</b> {now_kst_str} | <b>스캔 대상:</b> 총 {total_scanned}개 (S&amp;P1500+NDX100+신규성장주+프리마켓 Movers)<br>
        • <b>진단 로그:</b> 1차 +{FIRST_PASS_GAP_PCT:.0f}%↑ 포착 <b>{diag['first_pass_count']}건</b> ({fp_str}) | 필터 제외: {drop_str}
      </div>

      <h3>🔥 프리마켓 +{MIN_PRE_GAP_PCT:.0f}%↑ 갭상승 후보 ({len(df_ep)}개 · M&amp;A/증자 제외 실질 {valid_cnt}개)</h3>
      {table_html}

      {news_html}

      <div class="footer">
        • <b>실전 EP 4관문:</b> ① 시장 신호등 🟢 ② 진짜 대형 호재(<b>🚫증자주의 · 🚫M&amp;A피인수 제외</b>) ③ 첫 5분봉 고점 돌파 ④ U자 예상 거래량 10x + 손절폭 1.5 ADR 이내<br>
        • <b>Colab 자동 연동:</b> <code>output/ep_candidates.csv</code> 자동 갱신 완료 → 23:35(서머타임 22:35) Colab <code>▶</code>만 실행하세요.
      </div>
    </body>
    </html>
    """

    plain_text = (
        f"[프리마켓 EP 스캔 v1.3 | {target_str} | {now_kst_str}]\n"
        f"시장 신호등: {signal['status']}\n"
        f"QQQ: ${signal['close']} | 10일선: ${signal['ma10']} | 20일선: ${signal['ma20']} | 200일선: ${signal['ma200']}\n"
        f"진단 로그: 1차 포착 {diag['first_pass_count']}건 ({fp_str}) | 필터 제외: {drop_str}\n"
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
            part = MIMEBase("text", "csv", charset="utf-8")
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
    tickers, pm_movers_meta = fetch_core_universe()
    df_ep, diag = scan_premarket_ep(tickers, signal["target_date"], pm_movers_meta)

    csv_path = "output/ep_candidates.csv"
    if df_ep.empty:
        pd.DataFrame(columns=CSV_COLUMNS).to_csv(csv_path, index=False, encoding="utf-8-sig")
    else:
        df_for_csv = df_ep[(~df_ep["MA_Flag"]) & (~df_ep["Offering_Flag"])].copy()
        save_cols = [c for c in CSV_COLUMNS if c in df_for_csv.columns]
        df_for_csv[save_cols].to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"\n=== 프리마켓 EP 스캔 v1.3 완료 ({signal['target_date']}) | 후보 {len(df_ep)}개 ===")
    if not df_ep.empty:
        print(df_ep[["Ticker", "Pre_Price", "Pre_Gap(%)", "Pre_Vol_Disp", "Vol_Source", "Chart_Fit", "Catalyst"]].to_string(index=False))

    send_ep_email(now_kst_str, signal, df_ep, len(tickers), diag, csv_path)

if __name__ == "__main__":
    main()
