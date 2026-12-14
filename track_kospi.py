import io
import os
import re
import smtplib
import time
from datetime import datetime, timedelta, timezone
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import FinanceDataReader as fdr
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

# ==============================================================================
# 1. 기본 설정
# ==============================================================================
KST = timezone(timedelta(hours=9))
NOW_KST = datetime.now(KST)
TODAY_STR = NOW_KST.strftime("%Y-%m-%d")
TIME_STR = NOW_KST.strftime("%H:%M KST")

MIN_AMOUNT_EOK = 10.0          # 최소 거래대금 (10억 원)
LARGE_AMOUNT_EOK = 100.0       # 대형/우량 유동성 기준 (100억 원)
HIGH_VOL_STD_THRESHOLD = 3.0   # 최근 20일 일간 수익률 표준편차 3.0% 이상 = 고변동

TIER2_TOP_N = 10               # 메일 본문 Tier 2 최대 노출 개수
TIER3_TOP_N = 10               # 메일 본문 Tier 3 최대 노출 개수 (대형주 우선)
CHUNK_SIZE = 100               # yfinance 배치 다운로드 단위

# ETF / ETN / 스팩 / 리츠 등 비보통주 제외 필터
ETF_PREFIX_RE = re.compile(
    r"^(?:KODEX|TIGER|KBSTAR|ARIRANG|KOSEF|TIMEFOLIO|KoAct)\b|"
    r"^(?:RISE|ACE|SOL|PLUS|HANARO|KIWOOM|1Q|WON|TREX|FOCUS|SMART|HEROES|"
    r"UNICORN|VITA|KTOP|MIGHTY|POWER|BNK|HK|QV|TRUE|N2|마이티|에셋플러스|마이다스)\s",
    re.IGNORECASE,
)
EXCLUDE_KEYWORDS = (
    "스팩", "리츠", "인프라", "선박투자", "부동산투자",
    "ETN", "ETF", "레버리지", "인버스", "선물(", "액티브",
    "국고채", "회사채", "미국채", "통안채", "CD금리", "KOFR", "머니마켓", "커버드콜",
)
EXCLUDE_KW_RE = re.compile("|".join(re.escape(k) for k in EXCLUDE_KEYWORDS), re.IGNORECASE)

COMMON_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
}


# ==============================================================================
# 2. 코스피 순수 보통주 유니버스 수집 (ETF/ETN 차단 + 4단계 폴백)
# ==============================================================================
def _fetch_from_naver_mobile_api() -> pd.DataFrame:
    rows = []
    seen = set()
    fetched_cnt = 0
    headers = {**COMMON_HEADERS, "Referer": "https://m.stock.naver.com/"}

    for page in range(1, 60):
        url = f"https://m.stock.naver.com/api/stocks/marketValue/KOSPI?page={page}&pageSize=100"
        res = requests.get(url, headers=headers, timeout=15)
        res.raise_for_status()
        data = res.json()
        stocks = data.get("stocks") or []
        if not stocks:
            break

        fetched_cnt += len(stocks)
        for item in stocks:
            # 네이버 API 종목 구분 필터: ETF/ETN 제외하고 일반 주식(stock)만 채택
            stock_end_type = str(item.get("stockEndType", "")).strip().lower()
            if stock_end_type and stock_end_type != "stock":
                continue

            code = str(item.get("itemCode", "")).strip()
            name = str(item.get("stockName", "")).strip()
            if code and name and code not in seen:
                seen.add(code)
                rows.append({"Code": code, "Name": name})

        total_cnt = int(data.get("totalCount") or 0)
        if len(stocks) < 100 or (total_cnt > 0 and fetched_cnt >= total_cnt):
            break
        time.sleep(0.1)

    return pd.DataFrame(rows)


def _fetch_from_naver_pc_web() -> pd.DataFrame:
    rows = []
    seen = set()
    headers = {**COMMON_HEADERS, "Referer": "https://finance.naver.com/"}

    for page in range(1, 60):
        url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok=0&page={page}"
        res = requests.get(url, headers=headers, timeout=15)
        res.raise_for_status()
        html = res.content.decode("euc-kr", errors="ignore")
        soup = BeautifulSoup(html, "html.parser")

        added = 0
        for a in soup.select("table.type_2 a.tltle"):
            href = a.get("href", "")
            m = re.search(r"code=(\d{6})", href)
            if not m:
                continue
            code = m.group(1)
            name = a.get_text(strip=True)
            if code not in seen and name:
                seen.add(code)
                rows.append({"Code": code, "Name": name})
                added += 1

        if added == 0:
            break
        time.sleep(0.1)

    return pd.DataFrame(rows)


def fetch_kospi_universe() -> pd.DataFrame:
    df = pd.DataFrame()
    source_used = ""

    # 1차 시도: 네이버 증권 모바일 JSON API
    try:
        df = _fetch_from_naver_mobile_api()
        if not df.empty:
            source_used = "네이버 모바일 API"
    except Exception as e:
        print(f"[WARN] 네이버 모바일 API 조회 실패: {e}")

    # 2차 폴백: 네이버 금융 PC 시가총액 페이지
    if df.empty:
        try:
            df = _fetch_from_naver_pc_web()
            if not df.empty:
                source_used = "네이버 PC 웹"
        except Exception as e:
            print(f"[WARN] 네이버 PC 웹 조회 실패: {e}")

    # 3차 폴백: FinanceDataReader (KOSPI -> KRX)
    if df.empty:
        for market in ("KOSPI", "KRX"):
            try:
                raw = fdr.StockListing(market)
                if raw is not None and not raw.empty:
                    if market == "KRX" and "Market" in raw.columns:
                        raw = raw[raw["Market"].astype(str).str.upper() == "KOSPI"]
                    code_col = "Code" if "Code" in raw.columns else "Symbol"
                    df = raw[[code_col, "Name"]].rename(columns={code_col: "Code"})
                    if not df.empty:
                        source_used = f"FDR({market})"
                        break
            except Exception as e:
                print(f"[WARN] FDR {market} 조회 실패: {e}")

    # 4차 폴백: 한국거래소 KIND 상장법인목록
    if df.empty:
        try:
            url = (
                "https://kind.krx.co.kr/corpgeneral/corpList.do"
                "?method=download&searchType=13&marketType=stockMkt"
            )
            headers = {**COMMON_HEADERS, "Referer": "https://kind.krx.co.kr/"}
            res = requests.get(url, headers=headers, timeout=20)
            res.raise_for_status()
            tables = pd.read_html(io.BytesIO(res.content), encoding="euc-kr")
            raw = tables[0]
            df = raw[["종목코드", "회사명"]].rename(columns={"종목코드": "Code", "회사명": "Name"})
            if not df.empty:
                source_used = "KIND"
        except Exception as e:
            print(f"[WARN] KIND KOSPI 조회 실패: {e}")

    if df.empty:
        raise RuntimeError("모든 소스에서 코스피 종목 리스트를 가져오지 못했습니다.")

    df["Code"] = df["Code"].astype(str).str.strip().str.zfill(6)
    df["Name"] = df["Name"].astype(str).str.strip()

    is_common = df["Code"].str.fullmatch(r"\d{5}0")
    is_not_etf_prefix = ~df["Name"].str.contains(ETF_PREFIX_RE, na=False)
    is_not_excluded_kw = ~df["Name"].str.contains(EXCLUDE_KW_RE, na=False)

    df = (
        df[is_common & is_not_etf_prefix & is_not_excluded_kw]
        .drop_duplicates(subset=["Code"])
        .reset_index(drop=True)
    )
    print(f"[INFO] 종목 리스트 수집 성공 ({source_used}): 순수 보통주 {len(df)}개")
    return df


# ==============================================================================
# 3. yfinance 배치 시세 다운로드 (구버전/신버전 MultiIndex 모두 호환)
# ==============================================================================
def download_ohlcv_batch(codes: list[str], period: str = "6mo") -> dict[str, pd.DataFrame]:
    data_map: dict[str, pd.DataFrame] = {}

    for i in range(0, len(codes), CHUNK_SIZE):
        chunk = codes[i : i + CHUNK_SIZE]
        tickers = [f"{c}.KS" for c in chunk]
        try:
            raw = yf.download(
                tickers=tickers,
                period=period,
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                progress=False,
                threads=True,
            )
        except Exception as e:
            print(f"[WARN] 청크 {i}~{i + len(chunk)} 다운로드 실패: {e}")
            continue

        if raw is None or raw.empty:
            continue

        if isinstance(raw.columns, pd.MultiIndex):
            lvl0 = set(raw.columns.get_level_values(0))
            lvl1 = set(raw.columns.get_level_values(1))
            for code, ticker in zip(chunk, tickers):
                if ticker in lvl0:
                    sub = raw[ticker].copy()
                elif ticker in lvl1:
                    sub = raw.xs(ticker, axis=1, level=1).copy()
                else:
                    continue
                if "Close" in sub.columns:
                    sub = sub.dropna(subset=["Close"])
                    if not sub.empty:
                        data_map[code] = sub
        else:
            if len(chunk) == 1 and "Close" in raw.columns:
                sub = raw.dropna(subset=["Close"]).copy()
                if not sub.empty:
                    data_map[chunk[0]] = sub

        time.sleep(0.3)

    return data_map


# ==============================================================================
# 4. 분할매수·손절가 계산 (조화평균 기반 총시드 -10%)
# ==============================================================================
def calc_trade_plan(close_price: float, ma20: float, weights: tuple[float, float, float]) -> dict:
    w1, w2, w3 = weights
    p1 = close_price
    p2 = close_price * 0.95
    p3 = close_price * 0.90

    avg_price = 1.0 / ((w1 / p1) + (w2 / p2) + (w3 / p3))
    stop_loss = avg_price * 0.90
    target_1st = max(ma20, close_price * 1.02)

    return {
        "buy1": int(round(p1)),
        "buy2": int(round(p2)),
        "buy3": int(round(p3)),
        "avg_price": int(round(avg_price)),
        "stop_loss": int(round(stop_loss)),
        "target_1st": int(round(target_1st)),
    }


# ==============================================================================
# 5. Tier 1 · 2 · 3 계층형 평가 로직 (Tier 2 하한선 제거 + 긴 윗꼬리 차단)
# ==============================================================================
def evaluate_kospi_tiers(code: str, name: str, df: pd.DataFrame) -> dict | None:
    if df is None or len(df) < 35:
        return None

    df = df.sort_index().copy()
    required_cols = {"Open", "High", "Low", "Close", "Volume"}
    if not required_cols.issubset(df.columns):
        return None

    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(df) < 35:
        return None

    df["Amount"] = df["Close"] * df["Volume"]
    df["MA20"] = df["Close"].rolling(20).mean()
    df["STD20"] = df["Close"].rolling(20).std()
    df["BB_Lower"] = df["MA20"] - 2.0 * df["STD20"]
    df["Disp20"] = (df["Close"] / df["MA20"]) * 100.0
    df["Ret1D"] = df["Close"].pct_change() * 100.0

    vol20 = float(df["Ret1D"].tail(20).std())
    is_high_vol = vol20 >= HIGH_VOL_STD_THRESHOLD

    strict_pct = 0.20 if is_high_vol else 0.15
    df["Env_Strict"] = df["MA20"] * (1.0 - strict_pct)

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = macd - signal

    cur = df.iloc[-1]
    prev = df.iloc[-2]
    recent3 = df.iloc[-4:-1]

    if pd.isna(cur["MA20"]) or pd.isna(cur["BB_Lower"]) or cur["Close"] <= 0:
        return None

    cur_amt_eok = float(cur["Amount"]) / 1e8
    avg20_amt_eok = float(df["Amount"].tail(20).mean()) / 1e8
    if max(cur_amt_eok, avg20_amt_eok) < MIN_AMOUNT_EOK or cur["Volume"] <= 0:
        return None

    # 공통 반전 조건: MACD 음수 축소 + 하락 멈춤 캔들 (긴 윗꼬리 유성형 차단)
    macd_shrinking = bool((cur["MACD_Hist"] < 0) and (cur["MACD_Hist"] > prev["MACD_Hist"]))

    open_p = float(cur["Open"])
    high_p = float(cur["High"])
    low_p = float(cur["Low"])
    close_p = float(cur["Close"])

    body = abs(close_p - open_p)
    candle_range = max(high_p - low_p, 1e-9)
    lower_wick = min(open_p, close_p) - low_p
    upper_wick = high_p - max(open_p, close_p)

    # 긴 윗꼬리(전체 일봉 폭의 45% 초과) 매물 출회 캔들은 반전 신호에서 배제
    is_not_shooting_star = (upper_wick / candle_range) <= 0.45

    stop_candle = bool(
        is_not_shooting_star
        and (
            (close_p >= open_p)
            or (lower_wick / candle_range >= 0.45)
            or (body / candle_range <= 0.20 and close_p >= float(prev["Close"]) * 0.99)
        )
    )

    # [Tier 1] 기존 엄격 기준: BB + 엔벨로프(15/20%) 동시 이탈·재진입
    both_break_recent = bool(
        ((recent3["Low"] <= recent3["BB_Lower"]) & (recent3["Low"] <= recent3["Env_Strict"])).any()
    )
    both_break_now = bool((close_p <= float(cur["BB_Lower"])) and (close_p <= float(cur["Env_Strict"])))
    reentry_strict = bool(both_break_recent and (close_p > float(cur["Env_Strict"])))

    # [Tier 2] 실전 관찰군 (하한선 제거): 변동성별 이격도 상한 이하 + MACD축소 + 멈춤캔들
    disp_upper = 92.0 if is_high_vol else 95.0
    in_watch_disp = float(cur["Disp20"]) <= disp_upper
    bb_touch_recent = bool((df.iloc[-4:]["Low"] <= df.iloc[-4:]["BB_Lower"]).any())
    bb_reentry_or_near = bool(bb_touch_recent and (close_p >= float(cur["BB_Lower"]) * 0.995))

    # [Tier 3] 하락 진행 대기군: 이격도 92.5% 이하(BB 미이탈 포함) OR (이격도 94.0% 이하 + BB 하단 이탈)
    below_bb = close_p < float(cur["BB_Lower"])
    in_falling_wait = (float(cur["Disp20"]) <= 92.5) or (
        (float(cur["Disp20"]) <= 94.0) and below_bb
    )

    tier = None
    weights = (0.50, 0.25, 0.25)
    status_note = ""

    if (reentry_strict or both_break_now) and macd_shrinking and stop_candle:
        tier = "Tier1_정식"
        weights = (0.50, 0.25, 0.25)
        status_note = "동시이탈 후 재진입" if reentry_strict else "동시이탈 중 반전시그널"
    elif in_watch_disp and macd_shrinking and stop_candle:
        tier = "Tier2_실전관찰"
        weights = (0.30, 0.35, 0.35)
        status_note = "BB하단 반전+이격도 관찰" if bb_reentry_or_near else "과매도 이격 반전 관찰"
    elif in_falling_wait:
        tier = "Tier3_하락대기"
        weights = (0.30, 0.35, 0.35)
        status_note = "BB하단 이탈 진행" if below_bb else "이격 92.5% 이하 과매도"

    if tier is None:
        return None

    shock_drop_5d = bool((df["Ret1D"].tail(5) <= -10.0).any())
    low_6m = float(df["Low"].min())
    is_new_low = bool(low_p <= low_6m * 1.005)
    warn_tags = []
    if shock_drop_5d:
        warn_tags.append("5일내-10%급락")
    if is_new_low:
        warn_tags.append("6개월신저가")
    if not is_not_shooting_star:
        warn_tags.append("긴윗꼬리")
    warn_text = ",".join(warn_tags) if warn_tags else ""

    vol_ratio = float(cur["Volume"]) / max(float(df["Volume"].tail(20).mean()), 1.0)
    upside_to_ma20 = (float(cur["MA20"]) / close_p - 1.0) * 100.0
    plan = calc_trade_plan(close_p, float(cur["MA20"]), weights)

    return {
        "Date": str(df.index[-1].date()),
        "Tier": tier,
        "Code": code,
        "Name": name,
        "Is_Large": avg20_amt_eok >= LARGE_AMOUNT_EOK,
        "High_Vol": is_high_vol,
        "Env_Pct": int(strict_pct * 100),
        "Close": int(round(close_p)),
        "Change_Pct": round(float(cur["Ret1D"]), 2),
        "MA20": int(round(float(cur["MA20"]))),
        "BB_Lower": int(round(float(cur["BB_Lower"]))),
        "Env_Strict": int(round(float(cur["Env_Strict"]))),
        "Disp20": round(float(cur["Disp20"]), 2),
        "Upside_MA20_Pct": round(upside_to_ma20, 2),
        "MACD_Hist": round(float(cur["MACD_Hist"]), 2),
        "MACD_Shrinking": macd_shrinking,
        "Stop_Candle": stop_candle,
        "Vol_Ratio": round(vol_ratio, 2),
        "Amt_Eok": round(cur_amt_eok, 1),
        "Avg20_Amt_Eok": round(avg20_amt_eok, 1),
        "Shock_Warn": bool(shock_drop_5d or is_new_low),
        "Warn_Text": warn_text,
        "Status": status_note,
        "Split_Rule": "50:25:25" if tier == "Tier1_정식" else "30:35:35",
        "Buy1": plan["buy1"],
        "Buy2": plan["buy2"],
        "Buy3": plan["buy3"],
        "Target_1st": plan["target_1st"],
        "Stop_Loss": plan["stop_loss"],
    }


# ==============================================================================
# 6. 이메일 리포트 포맷팅 및 발송 (시크릿 변수명 자동 호환)
# ==============================================================================
def format_report_text(scanned_cnt: int, t1: pd.DataFrame, t2: pd.DataFrame, t3: pd.DataFrame) -> str:
    lines = [
        f"=== [코스피 이격도 · BB+엔벨로프 통합 스캔] {TODAY_STR} ({TIME_STR}) ===",
        f"스캔 대상: 코스피 순수 보통주 {scanned_cnt}개 (ETF/ETN 제외 · 거래대금 10억 이상)",
        f"요약: Tier 1 정식 {len(t1)}건 | Tier 2 실전관찰 {len(t2)}건 | Tier 3 하락대기 {len(t3)}건",
        "",
    ]

    # Tier 1
    lines.append(
        f"[Tier 1] 정식 매수 (BB+엔벨 15%/20% 동시 이탈·재진입 + MACD축소 + 멈춤캔들): {len(t1)}건"
    )
    if t1.empty:
        lines.append("  · 해당 종목 없음 (관망)")
    else:
        for idx, r in enumerate(t1.itertuples(), start=1):
            tag = "[대형] " if r.Is_Large else ""
            warn = f" [⚠{r.Warn_Text}]" if r.Warn_Text else ""
            lines.append(
                f"  {idx}. {tag}{r.Name}({r.Code}) | {r.Close:,}원({r.Change_Pct:+.2f}%) | "
                f"이격:{r.Disp20:.2f}% | 20일선여력:+{r.Upside_MA20_Pct:.1f}% | 대금:{r.Amt_Eok:.0f}억{warn}"
            )
            lines.append(
                f"     분할(50:25:25): {r.Buy1:,} / {r.Buy2:,} / {r.Buy3:,} | "
                f"1차익절(20일선): {r.Target_1st:,} | 전량손절(-10%): {r.Stop_Loss:,}"
            )
    lines.append("")

    # Tier 2
    t2_show = t2.head(TIER2_TOP_N)
    lines.append(
        f"[Tier 2] 실전 관찰군 (이격도 일반95%↓/고변동92%↓ + MACD축소 + 멈춤캔들): "
        f"총 {len(t2)}건 (상위 {len(t2_show)}건 표시)"
    )
    if t2_show.empty:
        lines.append("  · 해당 종목 없음")
    else:
        for idx, r in enumerate(t2_show.itertuples(), start=1):
            tag = "[대형] " if r.Is_Large else ""
            vol_tag = "고변동" if r.High_Vol else "일반"
            warn = f" [⚠{r.Warn_Text}]" if r.Warn_Text else ""
            lines.append(
                f"  {idx}. {tag}{r.Name}({r.Code}) [{vol_tag}] | {r.Close:,}원({r.Change_Pct:+.2f}%) | "
                f"이격:{r.Disp20:.2f}% | 여력:+{r.Upside_MA20_Pct:.1f}% | 거래량비:{r.Vol_Ratio:.2f}x | 대금:{r.Amt_Eok:.0f}억{warn}"
            )
            lines.append(
                f"     상태: {r.Status} | 분할(30:35:35): {r.Buy1:,} / {r.Buy2:,} / {r.Buy3:,} | "
                f"1차익절(20일선): {r.Target_1st:,} | 전량손절(-10%): {r.Stop_Loss:,}"
            )
    lines.append("")

    # Tier 3
    t3_show = t3.head(TIER3_TOP_N)
    lines.append(
        f"[Tier 3] 하락 진행 대기군 (이격 92.5% 이하 또는 94% 이하+BB이탈 · 반전 미확인 · 진입금지): "
        f"총 {len(t3)}건 (상위 {len(t3_show)}건 표시)"
    )
    if t3_show.empty:
        lines.append("  · 해당 종목 없음")
    else:
        for idx, r in enumerate(t3_show.itertuples(), start=1):
            tag = "[대형] " if r.Is_Large else ""
            warn = f" [⚠{r.Warn_Text}]" if r.Warn_Text else ""
            macd_ok = "O" if r.MACD_Shrinking else "X"
            candle_ok = "O" if r.Stop_Candle else "X"
            lines.append(
                f"  {idx}. {tag}{r.Name}({r.Code}) | {r.Close:,}원({r.Change_Pct:+.2f}%) | "
                f"이격:{r.Disp20:.2f}% | BB하단:{r.BB_Lower:,} | 대금:{r.Amt_Eok:.0f}억{warn}"
            )
            lines.append(
                f"     상태: {r.Status} | MACD축소:{macd_ok} · 멈춤캔들:{candle_ok} -> 반전 확인 후 진입"
            )

    lines.append("")
    lines.append("* 전체 스캔 결과는 첨부 CSV 파일(kospi_tiered_candidates.csv)에서 확인할 수 있습니다.")
    lines.append("* [⚠악재체크] 태그 종목은 유상증자·어닝쇼크·오버행 공시를 반드시 확인 후 배제하세요.")
    return "\n".join(lines)


def _get_first_env(keys: tuple[str, ...]) -> str:
    for key in keys:
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return ""


def send_email(subject: str, body_text: str, csv_path: str | None = None) -> None:
    email_addr = _get_first_env(
        ("EMAIL_ADDRESS", "GMAIL_USER", "SENDER_EMAIL", "EMAIL_USER", "EMAIL_SENDER")
    )
    email_pass = _get_first_env(
        ("EMAIL_PASSWORD", "GMAIL_PASS", "GMAIL_APP_PASSWORD", "EMAIL_PASS")
    )
    recipient = _get_first_env(
        ("RECIPIENT_EMAIL", "TO_EMAIL", "EMAIL_RECEIVER")
    ) or email_addr

    if not email_addr or not email_pass:
        raise RuntimeError(
            "이메일 발송 시크릿이 비어 있습니다. "
            "GitHub Secrets에 EMAIL_ADDRESS / EMAIL_PASSWORD (또는 GMAIL_USER / GMAIL_PASS)를 확인하세요."
        )

    msg = MIMEMultipart()
    msg["From"] = email_addr
    msg["To"] = recipient
    msg["Subject"] = subject
    msg.attach(MIMEText(body_text, "plain", "utf-8"))

    if csv_path and os.path.exists(csv_path):
        with open(csv_path, "rb") as f:
            part = MIMEApplication(f.read(), Name=os.path.basename(csv_path))
        part["Content-Disposition"] = f'attachment; filename="{os.path.basename(csv_path)}"'
        msg.attach(part)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(email_addr, email_pass)
        smtp.send_message(msg)

    print(f"[OK] 이메일 발송 완료: {subject}")


# ==============================================================================
# 7. 메인 실행
# ==============================================================================
def main() -> None:
    print(f"[INFO] 코스피 계층형 스크리너 시작 ({TODAY_STR} {TIME_STR})")
    universe = fetch_kospi_universe()
    print(f"[INFO] 스캔 대상 코스피 순수 보통주: {len(universe)}개")

    ohlcv_map = download_ohlcv_batch(universe["Code"].tolist(), period="6mo")
    print(f"[INFO] 시세 수집 완료: {len(ohlcv_map)}개")

    results = []
    for row in universe.itertuples():
        df_stock = ohlcv_map.get(row.Code)
        evaluated = evaluate_kospi_tiers(row.Code, row.Name, df_stock)
        if evaluated is not None:
            results.append(evaluated)

    columns = [
        "Date", "Tier", "Code", "Name", "Is_Large", "High_Vol", "Env_Pct",
        "Close", "Change_Pct", "MA20", "BB_Lower", "Env_Strict", "Disp20",
        "Upside_MA20_Pct", "MACD_Hist", "MACD_Shrinking", "Stop_Candle",
        "Vol_Ratio", "Amt_Eok", "Avg20_Amt_Eok", "Shock_Warn", "Warn_Text",
        "Status", "Split_Rule", "Buy1", "Buy2", "Buy3", "Target_1st", "Stop_Loss",
    ]
    res_df = pd.DataFrame(results, columns=columns)

    sort_cols = ["Is_Large", "Shock_Warn", "Disp20"]
    sort_asc = [False, True, True]

    t1 = res_df[res_df["Tier"] == "Tier1_정식"].sort_values(sort_cols, ascending=sort_asc)
    t2 = res_df[res_df["Tier"] == "Tier2_실전관찰"].sort_values(sort_cols, ascending=sort_asc)
    t3 = res_df[res_df["Tier"] == "Tier3_하락대기"].sort_values(sort_cols, ascending=sort_asc)

    csv_path = "kospi_tiered_candidates.csv"
    combined = pd.concat([t1, t2, t3], ignore_index=True)
    combined.to_csv(csv_path, index=False, encoding="utf-8-sig")

    subject = (
        f"[코스피 통합 스캔] {TODAY_STR} | "
        f"T1:{len(t1)} · T2:{len(t2)} · T3:{len(t3)}"
    )
    body_text = format_report_text(len(ohlcv_map), t1, t2, t3)
    print(body_text)

    send_email(subject, body_text, csv_path if not combined.empty else None)


if __name__ == "__main__":
    main()
