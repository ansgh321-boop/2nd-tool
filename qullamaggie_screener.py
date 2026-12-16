import os
import re
import ssl
import time
import smtplib
import datetime
import requests
import pandas as pd
import numpy as np
import yfinance as yf
import xml.etree.ElementTree as ET
from io import StringIO
from urllib.parse import quote_plus
from email import encoders
from email.mime.base import MIMEBase
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# ==========================================
# 0. 스크리너 핵심 기준 설정 (v2.4 · 대형/중소형 차등)
# ==========================================
LARGE_CAP_THRESHOLD = 10_000_000_000  # 대형주 구분 기준: 시가총액 $100억 ($10B)
MIN_PRICE = 5.0                       # 최소 주가 ($5 이상)
MIN_DOLLAR_VOL = 20_000_000           # 최소 일평균 거래대금 ($2,000만 이상)
SMALL_MID_CAP_TOP_N = 500             # 러셀 2000 / 중소형 성장주 추가 스캔 개수

# 선행 급등 & 박스권 조건 (쿨라메기 핵심 규칙)
MIN_PRIOR_MOVE_PCT = 30.0             # 최근 3개월(65일) 저점 대비 선행 급등 최소 폭 (+30% 이상)
MIN_BOX_RANGE_PCT = 1.2               # M&A 고정주(박스폭 1.2% 미만) 원천 제외 하한
MAX_BOX_RANGE_PCT = 15.0              # 최근 10일 횡보 박스권 최대 폭 (%)
MAX_VOL_RATIO_PCT = 90.0              # 50일 평균 대비 최근 5일 거래량 감소 기준 (%)
MIN_PIVOT_GAP_PCT = -7.0              # 10일 피벗 대비 최소 근접도 (%)

# 체급 × 시장 신호등 차등 ADR 기준 (%)
GREEN_LARGE_MIN_ADR = 2.0             # 🟢 상승장 대형주 최소 ADR (%)
GREEN_SMALL_MIN_ADR = 3.5             # 🟢 상승장 중소형주 최소 ADR (%)
RED_LARGE_MIN_ADR = 1.5               # 🔴 조정장 대형주 최소 ADR (%)
RED_SMALL_MIN_ADR = 2.0               # 🔴 조정장 중소형주 최소 ADR (%)
MA_BASE_ADR_FLOOR = 1.5               # 섹터 집계 전 M&A·초저변동 종목 원천 제외 기준 (%)
FORCE_GREEN_PRESET = False            # True 시 빨간불이어도 상승장 프리셋 사전 테스트

# 방어 섹터 자동 제외 (헬스케어 · 유틸리티 · 필수소비재)
EXCLUDE_DEFENSIVE_SECTORS = True
DEFENSIVE_SECTORS = {"Health Care", "Utilities", "Consumer Staples"}

CHUNK_SIZE = 150                      # yfinance 분할 다운로드 단위
TOP_N_PER_TIER = 15                   # 체급별(대형/중소) 최대 출력 종목 수

NASDAQ_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/market-activity/stocks/screener",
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

SECTOR_KR_MAP = {
    "Information Technology": "IT·테크",
    "Industrials": "산업재",
    "Financials": "금융",
    "Consumer Discretionary": "임의소비재",
    "Communication Services": "커뮤니케이션",
    "Energy": "에너지",
    "Materials": "소재",
    "Consumer Staples": "필수소비재",
    "Real Estate": "부동산",
    "Health Care": "헬스케어",
    "Utilities": "유틸리티",
    "Other": "기타",
}

def normalize_sector(raw_sector):
    if raw_sector is None or pd.isna(raw_sector):
        return "Other"
    s = str(raw_sector).strip()
    if not s or s.lower() in {"nan", "none", "unknown", "-", "n/a"}:
        return "Other"
    low = s.lower()
    if any(k in low for k in ("health", "pharma", "biotech")):
        return "Health Care"
    if "utilit" in low:
        return "Utilities"
    if any(k in low for k in ("tech", "software", "semiconductor")):
        return "Information Technology"
    if any(k in low for k in ("comm", "telecom", "media")):
        return "Communication Services"
    if any(k in low for k in ("discretionary", "cyclical", "retail")):
        return "Consumer Discretionary"
    if any(k in low for k in ("staple", "consumer defensive", "non-durable", "food")):
        return "Consumer Staples"
    if any(k in low for k in ("financ", "bank", "insur")):
        return "Financials"
    if any(k in low for k in ("industr", "capital goods", "aerospace", "defense", "transport")):
        return "Industrials"
    if "energy" in low:
        return "Energy"
    if any(k in low for k in ("material", "basic ind", "chemical", "metal")):
        return "Materials"
    if "real estate" in low:
        return "Real Estate"
    return "Other"

def sector_kr(norm_sector):
    return SECTOR_KR_MAP.get(norm_sector, norm_sector)

def clean_ticker(raw_symbol):
    if not isinstance(raw_symbol, str):
        return None
    sym = raw_symbol.strip().upper().replace(".", "-")
    if re.match(r"^[A-Z]{1,5}(-[A-Z])?$", sym):
        return sym
    return None

def parse_float(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).replace("$", "").replace(",", "").strip()
    if not s or s.lower() in {"nan", "none", "n/a", "--"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None

# ==========================================
# 1. 유니버스 + 시가총액 일괄 수집 (Nasdaq 스크리너 1회 호출 공유)
# ==========================================
def fetch_nasdaq_screener_all():
    """미국 전체 상장사 시가총액·섹터 맵 1회 조회 (대형/중소형 체급 자동 판별용)"""
    url = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=7000&download=true"
    mcap_map = {}
    rows = []
    try:
        res = requests.get(url, headers=NASDAQ_HEADERS, timeout=25)
        res.raise_for_status()
        rows = res.json().get("data", {}).get("rows", []) or []
        for r in rows:
            sym = clean_ticker(str(r.get("symbol", "")))
            mcap = parse_float(r.get("marketCap"))
            if sym and mcap and mcap > 0:
                mcap_map[sym] = mcap
        print(f"시가총액 맵 수집 완료: {len(mcap_map)}개 종목")
    except Exception as e:
        print(f"[참고] Nasdaq 시총 맵 조회 실패({e}) -> 유니버스·yfinance 폴백 사용")
    return mcap_map, rows

def fetch_ishares_holdings(url, top_n=500):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "text/csv,application/csv,text/plain,*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.ishares.com/us/products/239709/ishares-russell-2000-growth-etf",
    }
    res = requests.get(url, headers=headers, timeout=20)
    res.raise_for_status()
    lines = res.content.decode("utf-8-sig", errors="ignore").splitlines()
    header_idx = next((i for i, l in enumerate(lines[:35]) if "Ticker" in l and "Asset Class" in l), None)
    if header_idx is None:
        raise ValueError("iShares CSV 헤더 없음")

    df = pd.read_csv(StringIO("\n".join(lines[header_idx:])))
    ticker_col = next((c for c in df.columns if "Ticker" in c), None)
    asset_col = next((c for c in df.columns if "Asset Class" in c), None)
    weight_col = next((c for c in df.columns if "Weight" in c), None)
    sector_col = next((c for c in df.columns if "Sector" in c), None)

    df = df[df[asset_col].astype(str).str.strip().str.lower() == "equity"].copy()
    if weight_col:
        df["_weight"] = pd.to_numeric(
            df[weight_col].astype(str).str.replace("%", "", regex=False).str.replace(",", "", regex=False),
            errors="coerce"
        ).fillna(0.0)
        df = df.sort_values(by="_weight", ascending=False)

    results = {}
    for _, row in df.iterrows():
        sym = clean_ticker(str(row[ticker_col]))
        if not sym or sym in results:
            continue
        results[sym] = normalize_sector(row[sector_col] if sector_col else None)
        if len(results) >= top_n:
            break
    return results

def extract_small_mid_from_rows(rows, top_n=500):
    parsed = []
    for r in rows:
        sym = clean_ticker(str(r.get("symbol", "")))
        if not sym:
            continue
        mcap = parse_float(r.get("marketCap"))
        price = parse_float(r.get("lastsale"))
        if mcap and price and (300_000_000 <= mcap <= 15_000_000_000) and price >= MIN_PRICE:
            parsed.append((mcap, sym, normalize_sector(r.get("sector"))))
    parsed.sort(key=lambda x: x[0], reverse=True)
    results = {}
    for _, sym, sec in parsed:
        if sym not in results:
            results[sym] = sec
        if len(results) >= top_n:
            break
    if len(results) < 100:
        raise ValueError(f"Nasdaq API 추출 부족({len(results)}개)")
    return results

def fetch_wiki_sp400_sp600(top_n=600):
    headers = {"User-Agent": "Mozilla/5.0"}
    results = {}
    for url in (
        "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
        "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
    ):
        try:
            res = requests.get(url, headers=headers, timeout=15)
            res.raise_for_status()
            df = pd.read_html(StringIO(res.text))[0]
            sym_col = next((c for c in df.columns if "Symbol" in str(c) or "Ticker" in str(c)), None)
            sec_col = next((c for c in df.columns if "Sector" in str(c)), None)
            if not sym_col:
                continue
            for _, row in df.iterrows():
                sym = clean_ticker(str(row[sym_col]))
                if sym and sym not in results:
                    results[sym] = normalize_sector(row[sec_col] if sec_col else None)
                if len(results) >= top_n:
                    break
        except Exception as e:
            print(f"Wikipedia 중소형 수집 일부 실패({url}): {e}")
    return results

def get_us_universe():
    headers = {"User-Agent": "Mozilla/5.0"}
    mcap_map, nasdaq_rows = fetch_nasdaq_screener_all()
    meta_map = {}

    # 1) S&P 500
    sp_cnt = 0
    try:
        res_sp = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers, timeout=15)
        df_sp = pd.read_html(StringIO(res_sp.text))[0]
        for _, row in df_sp.iterrows():
            sym = clean_ticker(str(row["Symbol"]))
            if sym:
                meta_map[sym] = {
                    "universe": "SP500/NDX",
                    "sector": normalize_sector(row.get("GICS Sector")),
                    "market_cap": mcap_map.get(sym),
                }
                sp_cnt += 1
    except Exception as e:
        print(f"S&P 500 수집 실패: {e}")

    # 2) NASDAQ 100
    ndx_cnt = 0
    try:
        res_ndx = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100", headers=headers, timeout=15)
        for t in pd.read_html(StringIO(res_ndx.text)):
            col = "Ticker" if "Ticker" in t.columns else ("Symbol" if "Symbol" in t.columns else None)
            if col:
                sec_col = next((c for c in t.columns if "Sector" in str(c) or "Industry" in str(c)), None)
                for _, row in t.iterrows():
                    sym = clean_ticker(str(row[col]))
                    if sym and sym not in meta_map:
                        meta_map[sym] = {
                            "universe": "SP500/NDX",
                            "sector": normalize_sector(row[sec_col] if sec_col else None),
                            "market_cap": mcap_map.get(sym),
                        }
                        ndx_cnt += 1
                break
    except Exception as e:
        print(f"NASDAQ 100 수집 실패: {e}")

    # 3) 러셀 2000 / 중소형 성장주 3단계 우회 수집
    r2k_dict = {}
    r2k_source = "수집 실패"
    r2k_tag = "R2K_Growth"
    iwo_url = "https://www.ishares.com/us/products/239709/ishares-russell-2000-growth-etf/1467271812596.ajax?fileType=csv&fileName=IWO_holdings&dataType=fund"
    iwm_url = "https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/1467271812596.ajax?fileType=csv&fileName=IWM_holdings&dataType=fund"

    try:
        r2k_dict = fetch_ishares_holdings(iwo_url, top_n=SMALL_MID_CAP_TOP_N)
        r2k_source = "IWO(러셀2000 성장주)"
    except Exception:
        try:
            r2k_dict = fetch_ishares_holdings(iwm_url, top_n=SMALL_MID_CAP_TOP_N)
            r2k_source = "IWM(러셀2000)"
        except Exception:
            try:
                r2k_dict = extract_small_mid_from_rows(nasdaq_rows, top_n=SMALL_MID_CAP_TOP_N)
                r2k_source = "Nasdaq API(중소형 $3억~$150억)"
                r2k_tag = "MidSmall_API"
            except Exception:
                r2k_dict = fetch_wiki_sp400_sp600(top_n=SMALL_MID_CAP_TOP_N + 150)
                r2k_source = "S&P 400+600(중소형 우회)"
                r2k_tag = "SP400/600"

    r2k_cnt = 0
    for sym, sec in r2k_dict.items():
        if sym not in meta_map:
            meta_map[sym] = {
                "universe": r2k_tag,
                "sector": sec,
                "market_cap": mcap_map.get(sym),
            }
            r2k_cnt += 1

    stats = {
        "large_cap": sp_cnt + ndx_cnt,
        "r2k_growth": r2k_cnt,
        "r2k_source": r2k_source,
        "total": len(meta_map),
    }
    print(f"유니버스 수집 완료 -> 대형주(S&P500+NDX100): {stats['large_cap']}개 | {r2k_source}: {stats['r2k_growth']}개 | 합계: {stats['total']}개")
    return meta_map, stats

# ==========================================
# 2. 시장 신호등 (QQQ 10일선 vs 20일선, 200일선)
# ==========================================
def check_market_signal():
    qqq = yf.download("QQQ", period="1y", progress=False, auto_adjust=True)
    if isinstance(qqq.columns, pd.MultiIndex):
        qqq.columns = qqq.columns.get_level_values(0)
    close = qqq["Close"].dropna()
    ma10 = close.rolling(10).mean().iloc[-1]
    ma20 = close.rolling(20).mean().iloc[-1]
    ma200 = close.rolling(200).mean().iloc[-1]
    curr = close.iloc[-1]
    is_green = bool((ma10 > ma20) and (curr > ma200))
    return {
        "status": "🟢 매수 허용 (상승 추세)" if is_green else "🔴 매수 금지 (하락/조정장 - 현금 관망)",
        "is_green": is_green,
        "close": round(float(curr), 2),
        "ma10": round(float(ma10), 2),
        "ma20": round(float(ma20), 2),
        "ma200": round(float(ma200), 2),
    }

# ==========================================
# 3. 최종 후보 실적 · 수주 · 유상증자 · 시총 보정
# ==========================================
def fetch_catalyst_for_ticker(ticker, existing_mcap=None):
    eps_tag = "실적정보없음"
    news_tags = []
    top_headline = "-"
    top_link = ""
    ma_flag = False
    offering_flag = False
    mcap = existing_mcap

    try:
        tk = yf.Ticker(ticker)
        surprise_str = ""
        try:
            ed = tk.earnings_dates
            if ed is not None and not ed.empty:
                surp_col = next((c for c in ed.columns if "Surprise" in str(c)), None)
                rep_col = next((c for c in ed.columns if "Reported" in str(c)), None)
                if surp_col and rep_col:
                    valid = ed[ed[rep_col].notna()]
                    if not valid.empty and pd.notna(valid[surp_col].iloc[0]):
                        val_f = float(valid[surp_col].iloc[0])
                        pct = val_f * 100 if abs(val_f) <= 2.5 else val_f
                        surprise_str = f"EPS서프 {pct:+.1f}%"
        except Exception:
            pass

        rev_str = ""
        try:
            info = tk.info or {}
            if not mcap and info.get("marketCap"):
                mcap = float(info["marketCap"])
            rev_g = info.get("revenueGrowth")
            if rev_g is not None and pd.notna(rev_g):
                rev_str = f"매출{float(rev_g)*100:+.0f}%"
        except Exception:
            pass

        parts = [p for p in (surprise_str, rev_str) if p]
        if parts:
            eps_tag = " · ".join(parts)
    except Exception:
        pass

    try:
        query = (
            f'"{ticker}" (stock OR shares) (earnings OR guidance OR contract OR award OR acquisition OR offering OR dilution) '
            f'-quote -"stock price" -forecast -"price prediction" when:30d'
        )
        rss_url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
        res = requests.get(rss_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        if res.status_code == 200:
            root = ET.fromstring(res.content)
            items = root.findall(".//item")[:7]
            matched_keys = set()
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
                    matched_keys.add("🚫증자주의")
                if any(k in t_low for k in ("buyout", "all-cash", "to be acquired", "merger agreement", "takeover", "going private")):
                    ma_flag = True
                    matched_keys.add("⚠️M&A주의")
                if any(k in t_low for k in ("beat", "beats", "surprise", "tops estimates", "exceeds")):
                    matched_keys.add("실적상회")
                if any(k in t_low for k in ("raises guidance", "lifts outlook", "raises outlook", "boosts guidance")):
                    matched_keys.add("가이던스↑")
                if any(k in t_low for k in ("contract", "award", "backlog", "order", "deal", "wins $")):
                    matched_keys.add("대형수주")
                if any(k in t_low for k in ("s&p 500", "added to", "fda approval")):
                    matched_keys.add("편입/승인")

            warn_tags = [k for k in ("🚫증자주의", "⚠️M&A주의") if k in matched_keys]
            pos_tags = sorted([k for k in matched_keys if k not in warn_tags])
            news_tags = warn_tags + pos_tags
    except Exception:
        pass

    tag_str = " / ".join(news_tags) if news_tags else "일반흐름"
    return {
        "Catalyst_Summary": f"{eps_tag} | {tag_str}",
        "News_Headline": top_headline,
        "News_Link": top_link,
        "MA_Flag": ma_flag,
        "Offering_Flag": offering_flag,
        "MarketCap": mcap,
    }

# ==========================================
# 4. 섹터 집중도 집계 헬퍼
# ==========================================
def summarize_sectors(df, top_k=5):
    if df.empty:
        return []
    total = len(df)
    grouped = []
    for sec, grp in df.groupby("Sector"):
        grp_sorted = grp.sort_values(by="Mom_Score", ascending=False)
        cnt = len(grp_sorted)
        grouped.append({
            "sector": sec,
            "label": sector_kr(sec),
            "count": cnt,
            "pct": round(cnt / total * 100, 1),
            "avg_ret_3m": round(float(grp_sorted["Ret_3M(%)"].mean()), 1),
            "top_tickers": grp_sorted["Ticker"].head(3).tolist(),
        })
    grouped.sort(key=lambda x: (x["count"], x["avg_ret_3m"]), reverse=True)
    return grouped[:top_k]

# ==========================================
# 5. 쿨라메기 돌파 매매 스크리너 (대형/중소형 차등 필터링)
# ==========================================
def run_qullamaggie_screener(meta_map, large_min_adr, small_min_adr):
    tickers = sorted(list(meta_map.keys()))
    total_chunks = (len(tickers) + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"총 {len(tickers)}개 종목 분할 다운로드 시작 ({total_chunks}개 배치)...")

    metrics = []
    for i in range(0, len(tickers), CHUNK_SIZE):
        chunk = tickers[i:i + CHUNK_SIZE]
        batch_no = i // CHUNK_SIZE + 1
        print(f"  [{batch_no}/{total_chunks}] {len(chunk)}개 종목 다운로드 중...")

        try:
            data = yf.download(
                chunk, period="1y", group_by="ticker",
                progress=False, auto_adjust=True, threads=True
            )
        except Exception as e:
            print(f"  배치 {batch_no} 다운로드 실패: {e}")
            continue

        is_multi = isinstance(data.columns, pd.MultiIndex)
        for t in chunk:
            try:
                if is_multi:
                    if t not in data.columns.get_level_values(0):
                        continue
                    df = data[t].dropna()
                else:
                    df = data.dropna()

                if len(df) < 130:
                    continue

                close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]
                curr_close = float(close.iloc[-1])
                avg_dollar_vol = float((close.iloc[-20:] * vol.iloc[-20:]).mean())
                if curr_close < MIN_PRICE or avg_dollar_vol < MIN_DOLLAR_VOL:
                    continue

                ret_1m = (curr_close / float(close.iloc[-22]) - 1) * 100
                ret_3m = (curr_close / float(close.iloc[-64]) - 1) * 100
                ret_6m = (curr_close / float(close.iloc[-127]) - 1) * 100

                ma20 = float(close.rolling(20).mean().iloc[-1])
                ma50 = float(close.rolling(50).mean().iloc[-1])

                box_high = float(high.iloc[-10:].max())
                box_low = float(low.iloc[-10:].min())
                box_range_pct = (box_high - box_low) / box_low * 100
                pivot_gap_pct = (curr_close / box_high - 1) * 100

                low_65d = float(low.iloc[-65:].min())
                prior_move_3m = (box_high / low_65d - 1) * 100 if low_65d > 0 else 0.0

                vol_5d = float(vol.iloc[-5:].mean())
                vol_50d = float(vol.iloc[-50:].mean())
                vol_ratio = (vol_5d / vol_50d) * 100 if vol_50d > 0 else 100.0
                adr_20 = float(((high.iloc[-20:] / low.iloc[-20:]) - 1).mean() * 100)

                info = meta_map.get(t, {"universe": "Other", "sector": "Other", "market_cap": None})
                norm_sec = normalize_sector(info["sector"])
                mcap = info.get("market_cap")
                if mcap is not None and mcap > 0:
                    cap_tier = "대형" if mcap >= LARGE_CAP_THRESHOLD else "중소"
                    mcap_b = round(mcap / 1e9, 1)
                else:
                    cap_tier = "대형" if info["universe"] == "SP500/NDX" else "중소"
                    mcap_b = np.nan

                metrics.append({
                    "Ticker": t,
                    "Cap_Tier": cap_tier,
                    "MarketCap_B": mcap_b,
                    "Universe": info["universe"],
                    "Sector": norm_sec,
                    "Sector_KR": sector_kr(norm_sec),
                    "Close": round(curr_close, 2),
                    "Prior_3M(%)": round(prior_move_3m, 1),
                    "Ret_1M(%)": round(ret_1m, 1),
                    "Ret_3M(%)": round(ret_3m, 1),
                    "Ret_6M(%)": round(ret_6m, 1),
                    "Mom_Score": round((ret_1m + ret_3m + ret_6m) / 3, 1),
                    "Pivot_10D": round(box_high, 2),
                    "Pivot_Gap(%)": round(pivot_gap_pct, 2),
                    "Box_Range(%)": round(box_range_pct, 2),
                    "Vol_5D_vs_50D(%)": round(vol_ratio, 1),
                    "ADR_20(%)": round(adr_20, 2),
                    "Above_MA": (curr_close > ma20) and (ma20 > ma50),
                    "_raw_mcap": mcap,
                })
            except Exception:
                continue

        if batch_no < total_chunks:
            time.sleep(1.5)

    empty_stats = {
        "ma_excluded": 0, "defensive_excluded": 0, "active_leaders_total": 0,
        "leader_sectors": [], "candidate_sectors": [],
    }
    df_all = pd.DataFrame(metrics)
    if df_all.empty:
        return df_all, empty_stats

    # 섹터 집계 전 M&A·저변동 종목 선제외
    ma_mask = (df_all["ADR_20(%)"] < MA_BASE_ADR_FLOOR) | (df_all["Box_Range(%)"] < MIN_BOX_RANGE_PCT)
    ma_excluded = int(ma_mask.sum())
    df_clean = df_all[~ma_mask].copy()
    if df_clean.empty:
        return df_clean, empty_stats

    cutoff = df_clean["Mom_Score"].quantile(0.85)
    raw_leaders = df_clean[df_clean["Mom_Score"] >= cutoff].copy()

    if EXCLUDE_DEFENSIVE_SECTORS:
        defensive_mask = raw_leaders["Sector"].isin(DEFENSIVE_SECTORS)
        defensive_excluded = int(defensive_mask.sum())
        leaders = raw_leaders[~defensive_mask].copy()
    else:
        defensive_excluded = 0
        leaders = raw_leaders.copy()

    # 공통 돌파 조건 + 체급별 차등 ADR 필터
    base_cond = (
        (leaders["Above_MA"] == True) &
        (leaders["Prior_3M(%)"] >= MIN_PRIOR_MOVE_PCT) &
        (leaders["Ret_3M(%)"] > 0) &
        (leaders["Box_Range(%)"] >= MIN_BOX_RANGE_PCT) &
        (leaders["Box_Range(%)"] <= MAX_BOX_RANGE_PCT) &
        (leaders["Vol_5D_vs_50D(%)"] <= MAX_VOL_RATIO_PCT) &
        (leaders["Pivot_Gap(%)"] >= MIN_PIVOT_GAP_PCT)
    )

    large_cands = leaders[base_cond & (leaders["Cap_Tier"] == "대형") & (leaders["ADR_20(%)"] >= large_min_adr)].sort_values(
        by=["Mom_Score", "Prior_3M(%)"], ascending=False
    ).head(TOP_N_PER_TIER)

    small_cands = leaders[base_cond & (leaders["Cap_Tier"] == "중소") & (leaders["ADR_20(%)"] >= small_min_adr)].sort_values(
        by=["Mom_Score", "Prior_3M(%)"], ascending=False
    ).head(TOP_N_PER_TIER)

    candidates = pd.concat([large_cands, small_cands], ignore_index=True)

    if not candidates.empty:
        print(f"최종 후보 {len(candidates)}개(대형 {len(large_cands)} · 중소 {len(small_cands)}) 촉매 웹검색 중...")
        cat_summaries, headlines, links, ma_flags, off_flags = [], [], [], [], []
        updated_tiers, updated_mcap_b = [], []

        for _, row in candidates.iterrows():
            c_info = fetch_catalyst_for_ticker(row["Ticker"], row["_raw_mcap"])
            cat_summaries.append(c_info["Catalyst_Summary"])
            headlines.append(c_info["News_Headline"])
            links.append(c_info["News_Link"])
            ma_flags.append(c_info["MA_Flag"])
            off_flags.append(c_info["Offering_Flag"])

            mc = c_info["MarketCap"]
            if mc and mc > 0:
                updated_tiers.append("대형" if mc >= LARGE_CAP_THRESHOLD else "중소")
                updated_mcap_b.append(round(mc / 1e9, 1))
            else:
                updated_tiers.append(row["Cap_Tier"])
                updated_mcap_b.append(row["MarketCap_B"])
            time.sleep(0.3)

        candidates["Cap_Tier"] = updated_tiers
        candidates["MarketCap_B"] = updated_mcap_b
        candidates["Catalyst"] = cat_summaries
        candidates["News_Headline"] = headlines
        candidates["News_Link"] = links
        candidates["MA_News_Flag"] = ma_flags
        candidates["Offering_Flag"] = off_flags

        # 시총 보정 후 차등 ADR 기준 최종 재확인
        adr_ok = (
            ((candidates["Cap_Tier"] == "대형") & (candidates["ADR_20(%)"] >= large_min_adr)) |
            ((candidates["Cap_Tier"] == "중소") & (candidates["ADR_20(%)"] >= small_min_adr))
        )
        candidates = candidates[adr_ok].sort_values(
            by=["Cap_Tier", "Offering_Flag", "MA_News_Flag", "Mom_Score", "Prior_3M(%)"],
            ascending=[True, True, True, False, False]
        ).drop(columns=["_raw_mcap"]).reset_index(drop=True)

    sector_stats = {
        "ma_excluded": ma_excluded,
        "defensive_excluded": defensive_excluded,
        "active_leaders_total": len(leaders),
        "leader_sectors": summarize_sectors(leaders, top_k=5),
        "candidate_sectors": summarize_sectors(candidates, top_k=5),
    }
    return candidates, sector_stats

# ==========================================
# 6. 이메일 발송 (대형주 표 · 중소형주 표 분리 출력)
# ==========================================
def build_sector_summary_blocks(sector_stats):
    leader_sectors = sector_stats["leader_sectors"]
    cand_sectors = sector_stats["candidate_sectors"]
    active_total = sector_stats["active_leaders_total"]
    def_excluded = sector_stats["defensive_excluded"]
    ma_excluded = sector_stats["ma_excluded"]

    if leader_sectors:
        top1 = leader_sectors[0]
        headline = f"🔥 최다 주도주 집중 섹터: <b>{top1['label']}</b> ({top1['count']}종목 · {top1['pct']}%)"
        rows_html = []
        for idx, s in enumerate(leader_sectors, 1):
            rows_html.append(
                f"<tr>"
                f"<td style='text-align:center;font-weight:bold;'>{idx}</td>"
                f"<td style='text-align:left;font-weight:bold;'>{s['label']}</td>"
                f"<td style='text-align:right;'>{s['count']}개 ({s['pct']}%)</td>"
                f"<td style='text-align:right;'>+{s['avg_ret_3m']}%</td>"
                f"<td style='text-align:left;color:#374151;'>{', '.join(s['top_tickers'])}</td>"
                f"</tr>"
            )
        leader_table_html = (
            "<table class='sector-table'>"
            "<thead><tr><th>순위</th><th>주도 섹터</th><th>종목 수(비중)</th><th>평균 3M 수익률</th><th>대표 주도주 (M&amp;A 제외)</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table>"
        )
    else:
        headline = "주도 섹터 집계 데이터가 없습니다."
        leader_table_html = ""

    cand_line = " · ".join([f"{s['label']} {s['count']}개" for s in cand_sectors]) if cand_sectors else "조건 충족 종목 없음"

    html_block = f"""
    <div class="sector-box">
      <div style="font-size: 14.5px; margin-bottom: 6px;">{headline}</div>
      <div style="font-size: 12.5px; color: #374151; margin-bottom: 10px;">
        • 모멘텀 상위 15% 주도주 <b>{active_total}개</b> 기준 (M&amp;A·저변동 <b>{ma_excluded}개 선제외</b> · 헬스케어/유틸/필수소비재 <b>{def_excluded}개 제외</b>)<br>
        • 최종 돌파 대기 후보 분포: <b>{cand_line}</b>
      </div>
      {leader_table_html}
    </div>
    """

    plain_lines = [
        f"[주도 섹터 집중도 요약 (M&A·저변동 {ma_excluded}개 선제외 · 방어주 {def_excluded}개 제외 · 활성 주도주 {active_total}개)]"
    ]
    for idx, s in enumerate(leader_sectors, 1):
        plain_lines.append(
            f"  {idx}. {s['label']}: {s['count']}개 ({s['pct']}%) | 평균 3M +{s['avg_ret_3m']}% | 대표: {', '.join(s['top_tickers'])}"
        )
    plain_lines.append(f"  -> 최종 돌파 후보 섹터 분포: {cand_line}")
    return html_block, "\n".join(plain_lines)

def format_tier_table_html(df_tier, empty_msg):
    if df_tier.empty:
        return f"<p style='color:#6b7280;font-size:13px;'>{empty_msg}</p>", empty_msg
    disp_cols = [
        "Ticker", "MarketCap_B", "Sector_KR", "Close", "Pivot_10D", "Pivot_Gap(%)",
        "Prior_3M(%)", "Box_Range(%)", "Vol_5D_vs_50D(%)", "ADR_20(%)", "Catalyst"
    ]
    renamed = df_tier[disp_cols].rename(columns={"MarketCap_B": "시총($B)", "Sector_KR": "Sector"})
    return renamed.to_html(index=False, border=0, classes="stock-table"), renamed.to_string(index=False)

def build_catalyst_news_html(candidates):
    if candidates.empty:
        return ""
    items_html = []
    for _, row in candidates.iterrows():
        t = row["Ticker"]
        tier = row["Cap_Tier"]
        cat = row.get("Catalyst", "-")
        hl = row.get("News_Headline", "-")
        link = row.get("News_Link", "")
        warn_style = "color:#b91c1c;font-weight:bold;" if (row.get("Offering_Flag") or row.get("MA_News_Flag")) else ""
        link_html = f"<a href='{link}' style='color:#1d4ed8;text-decoration:none;'>{hl}</a>" if link else hl
        items_html.append(f"<li style='margin-bottom:6px;'><b style='{warn_style}'>[{tier}] {t}</b> ({cat}) — {link_html}</li>")
    return (
        "<div class='news-box'>"
        "<div style='font-size:14px;font-weight:bold;margin-bottom:8px;'>📰 후보 종목 실적 · 수주 · 유상증자 웹검색 브리핑 (최근 30일)</div>"
        f"<ul style='margin:0;padding-left:18px;font-size:12.5px;'>{''.join(items_html)}</ul>"
        "</div>"
    )

def send_email_report(today_str, signal, stats, active_mode, large_adr, small_adr, candidates, sector_stats, csv_path):
    sender = os.environ.get("EMAIL_ADDRESS", "").strip()
    password = os.environ.get("EMAIL_PASSWORD", "").strip()
    if not sender or not password:
        print("⚠️ EMAIL_ADDRESS 또는 EMAIL_PASSWORD 환경변수가 비어 있어 이메일 발송을 건너뜁니다.")
        return

    df_large = candidates[candidates["Cap_Tier"] == "대형"] if not candidates.empty else pd.DataFrame()
    df_small = candidates[candidates["Cap_Tier"] == "중소"] if not candidates.empty else pd.DataFrame()

    top_sector_tag = f" | 주도:{sector_stats['leader_sectors'][0]['label']}" if sector_stats["leader_sectors"] else ""
    light_emoji = "🟢" if signal["is_green"] else "🔴"

    if signal["is_green"]:
        subject = f"[쿨라메기 {light_emoji}] {today_str} 돌파 후보 대형 {len(df_large)} · 중소 {len(df_small)}{top_sector_tag}"
        banner_bg, banner_border = "#e8f5e9", "#2e7d32"
        banner_msg = f"상승장 신호등 점등 — 체급별 차등 기준(대형 ADR {large_adr}%↑·1.5x·0.5% / 중소 ADR {small_adr}%↑·2.0x·0.3%) 진입 허용"
    else:
        subject = f"[쿨라메기 {light_emoji}] {today_str} 매수 금지 · 대형 {len(df_large)} · 중소 {len(df_small)}{top_sector_tag}"
        banner_bg, banner_border = "#ffebee", "#c62828"
        banner_msg = "경고: QQQ 10일선 < 20일선 또는 200일선 이탈 상태입니다. 원칙상 신규 돌파 매수를 금지하고 현금을 지키세요."

    sector_html, sector_plain = build_sector_summary_blocks(sector_stats)
    large_html, large_plain = format_tier_table_html(df_large, f"조건 충족 대형주 없음 (시총 $100억↑ · ADR {large_adr}%↑)")
    small_html, small_plain = format_tier_table_html(df_small, f"조건 충족 중소형주 없음 (시총 $100억↓ · ADR {small_adr}%↑)")
    catalyst_html = build_catalyst_news_html(candidates)

    html_body = f"""
    <html>
    <head>
      <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Malgun Gothic', sans-serif; color: #222; line-height: 1.5; }}
        .box {{ background: {banner_bg}; border-left: 5px solid {banner_border}; padding: 14px 16px; border-radius: 6px; margin-bottom: 14px; }}
        .sector-box {{ background: #f0f7ff; border-left: 5px solid #2563eb; padding: 14px 16px; border-radius: 6px; margin-bottom: 14px; }}
        .news-box {{ background: #f9fafb; border: 1px solid #e5e7eb; padding: 14px 16px; border-radius: 6px; margin-top: 16px; }}
        .meta {{ font-size: 12.5px; color: #374151; margin-bottom: 14px; }}
        .sector-table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; background: #ffffff; }}
        .sector-table th {{ background-color: #1e3a8a; color: #ffffff; padding: 6px 8px; text-align: left; }}
        .sector-table td {{ border-bottom: 1px solid #dbeafe; padding: 6px 8px; }}
        .stock-table {{ border-collapse: collapse; width: 100%; font-size: 12px; margin-bottom: 16px; }}
        .stock-table th {{ background-color: #1f2937; color: #ffffff; padding: 7px 6px; text-align: right; }}
        .stock-table th:nth-child(1), .stock-table th:nth-child(3), .stock-table th:last-child {{ text-align: left; }}
        .stock-table td {{ border-bottom: 1px solid #e5e7eb; padding: 7px 6px; text-align: right; }}
        .stock-table td:nth-child(1) {{ text-align: left; font-weight: bold; color: #111827; }}
        .stock-table td:nth-child(3), .stock-table td:last-child {{ text-align: left; color: #374151; }}
        .stock-table tr:nth-child(even) {{ background-color: #f9fafb; }}
        .tier-title {{ margin: 16px 0 6px 0; font-size: 15px; color: #111827; border-bottom: 2px solid #e5e7eb; padding-bottom: 4px; }}
        .footer {{ margin-top: 18px; font-size: 12px; color: #6b7280; border-top: 1px solid #e5e7eb; padding-top: 10px; }}
      </style>
    </head>
    <body>
      <h2>🚦 쿨라메기 돌파 매매 스크리너 v2.4 ({today_str} · 대형/중소형 차등)</h2>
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

      {sector_html}

      <div class="meta">
        • <b>적용 모드:</b> {active_mode} | <b>체급 기준:</b> 시총 $100억($10B) 경계<br>
        • <b>차등 ADR:</b> 대형주 <b>{large_adr}%↑</b> (실시간 거래량 1.5x · 리스크 0.5%) / 중소형주 <b>{small_adr}%↑</b> (실시간 거래량 2.0x · 리스크 0.3%)<br>
        • <b>스캔 유니버스:</b> 대형주(S&amp;P500+NDX100) {stats['large_cap']}개 + {stats['r2k_source']} {stats['r2k_growth']}개 (총 {stats['total']}개)
      </div>

      <h3 class="tier-title">🏢 [1-A] 대형주 돌파 대기 후보 ({len(df_large)}개 · 시총 $100억↑ · ADR {large_adr}%↑)</h3>
      {large_html}

      <h3 class="tier-title">🚀 [1-B] 중소형주 돌파 대기 후보 ({len(df_small)}개 · 시총 $100억↓ · ADR {small_adr}%↑)</h3>
      {small_html}

      {catalyst_html}

      <div class="footer">
        • <b>공통 필터:</b> 주가 ${MIN_PRICE:.0f}↑ · 거래대금 $2,000만↑ · 정배열 · 선행 3M +{MIN_PRIOR_MOVE_PCT:.0f}%↑ · 10일 박스 {MIN_BOX_RANGE_PCT}~{MAX_BOX_RANGE_PCT}% · 거래량 {MAX_VOL_RATIO_PCT}%↓ · 방어3섹터·M&amp;A 제외<br>
        • <b>Colab 자동 연동:</b> <code>output/qullamaggie_candidates.csv</code>에 <code>Cap_Tier</code>(대형/중소)가 저장되어 Colab v3.2에서 자동으로 체급별 표와 차등 알람이 적용됩니다.
      </div>
    </body>
    </html>
    """

    plain_text = (
        f"[쿨라메기 스크리너 v2.4 | {today_str}]\n"
        f"시장 신호등: {signal['status']} | 모드: {active_mode}\n"
        f"QQQ: ${signal['close']} | 10일선: ${signal['ma10']} | 20일선: ${signal['ma20']} | 200일선: ${signal['ma200']}\n"
        f"{banner_msg}\n\n{sector_plain}\n\n"
        f"[1-A] 대형주 돌파 후보 ({len(df_large)}개 · 시총 $100억↑ · ADR {large_adr}%↑)\n{large_plain}\n\n"
        f"[1-B] 중소형주 돌파 후보 ({len(df_small)}개 · 시총 $100억↓ · ADR {small_adr}%↑)\n{small_plain}"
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
        print(f"✅ 이메일 발송 완료: {sender}")
    except Exception as e:
        print(f"❌ 이메일 발송 실패: {e}")

def main():
    os.makedirs("output", exist_ok=True)
    kst = datetime.timezone(datetime.timedelta(hours=9))
    today_str = datetime.datetime.now(kst).strftime("%Y-%m-%d")

    signal = check_market_signal()
    use_green_preset = signal["is_green"] or FORCE_GREEN_PRESET
    large_adr = GREEN_LARGE_MIN_ADR if use_green_preset else RED_LARGE_MIN_ADR
    small_adr = GREEN_SMALL_MIN_ADR if use_green_preset else RED_SMALL_MIN_ADR
    active_mode = (
        "🟢 상승장 공격 프리셋 (체급별 차등 ADR)"
        if use_green_preset
        else "🔴 조정장 관찰 프리셋 (체급별 차등 ADR)"
    )

    meta_map, stats = get_us_universe()
    candidates, sector_stats = run_qullamaggie_screener(meta_map, large_min_adr=large_adr, small_min_adr=small_adr)

    csv_path = "output/qullamaggie_candidates.csv"
    candidates.to_csv(csv_path, index=False, encoding="utf-8-sig")

    _, sector_plain = build_sector_summary_blocks(sector_stats)
    df_large = candidates[candidates["Cap_Tier"] == "대형"] if not candidates.empty else pd.DataFrame()
    df_small = candidates[candidates["Cap_Tier"] == "중소"] if not candidates.empty else pd.DataFrame()

    cols = ["Ticker", "MarketCap_B", "Sector_KR", "Close", "Pivot_10D", "Pivot_Gap(%)", "Prior_3M(%)", "Box_Range(%)", "Vol_5D_vs_50D(%)", "ADR_20(%)", "Catalyst"]
    summary_lines = [
        f"# 쿨라메기 돌파 매매 스크리너 v2.4 ({today_str})",
        f"## 🚦 시장 신호등: {signal['status']}",
        f"- **적용 모드:** {active_mode} (대형 ADR {large_adr}%↑ / 중소 ADR {small_adr}%↑)",
        f"- **QQQ 종가:** ${signal['close']} | **10일선:** ${signal['ma10']} | **20일선:** ${signal['ma20']} | **200일선:** ${signal['ma200']}",
        "", "## 🔥 주도 섹터 집중도 요약", "```text", sector_plain, "```", "",
        f"## 🏢 [1-A] 대형주 돌파 대기 후보 ({len(df_large)}개)",
        df_large[cols].rename(columns={"MarketCap_B": "시총($B)", "Sector_KR": "Sector"}).to_markdown(index=False) if not df_large.empty else "조건 충족 대형주 없음",
        "",
        f"## 🚀 [1-B] 중소형주 돌파 대기 후보 ({len(df_small)}개)",
        df_small[cols].rename(columns={"MarketCap_B": "시총($B)", "Sector_KR": "Sector"}).to_markdown(index=False) if not df_small.empty else "조건 충족 중소형주 없음",
    ]
    with open("output/qullamaggie_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    print("\n".join(summary_lines))
    send_email_report(today_str, signal, stats, active_mode, large_adr, small_adr, candidates, sector_stats, csv_path)

if __name__ == "__main__":
    main()
