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

TOP_MARKETCAP_N = 200          # 스캔 대상: 코스피 시가총액 상위 200개 보통주
MIN_AVG_AMT_EOK = 100.0        # 최근 20일 평균 거래대금 최소 100억 원
MIN_ATR_PCT = 2.5              # 10거래일 +10% 탄력용 최소 ATR(20) 2.5%
FOREIGN_CONSEC_DAYS = 3        # 핵심 교집합 기준: 외국인 최소 연속 순매수 일수

TAKE_PROFIT_PCT = 0.10         # 목표 익절 +10%
STOP_LOSS_PCT = -0.05          # 손절 -5%
MAX_HOLD_DAYS = 10             # 타임스탑: 최대 10거래일

TOP_WATCH_N = 10               # 메일 본문 종합 상위 관찰군 표시 개수
CHUNK_SIZE = 50                # yfinance 배치 크기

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
# 2. 코스피 시총 상위 보통주 수집 (4단계 폴백)
# ==============================================================================
def _fetch_from_naver_mobile_api(limit: int) -> pd.DataFrame:
    rows, seen = [], set()
    headers = {**COMMON_HEADERS, "Referer": "https://m.stock.naver.com/"}

    for page in range(1, 20):
        url = f"https://m.stock.naver.com/api/stocks/marketValue/KOSPI?page={page}&pageSize=100"
        res = requests.get(url, headers=headers, timeout=15)
        res.raise_for_status()
        stocks = res.json().get("stocks") or []
        if not stocks:
            break

        for item in stocks:
            stock_end_type = str(item.get("stockEndType", "")).strip().lower()
            if stock_end_type and stock_end_type != "stock":
                continue
            code = str(item.get("itemCode", "")).strip().zfill(6)
            name = str(item.get("stockName", "")).strip()
            if not re.fullmatch(r"\d{5}0", code):
                continue
            if ETF_PREFIX_RE.search(name) or EXCLUDE_KW_RE.search(name):
                continue
            if code not in seen:
                seen.add(code)
                rows.append({"Code": code, "Name": name})
                if len(rows) >= limit:
                    return pd.DataFrame(rows)
        time.sleep(0.1)

    return pd.DataFrame(rows)


def _fetch_from_naver_pc_web(limit: int) -> pd.DataFrame:
    rows, seen = [], set()
    headers = {**COMMON_HEADERS, "Referer": "https://finance.naver.com/"}

    for page in range(1, 20):
        url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok=0&page={page}"
        res = requests.get(url, headers=headers, timeout=15)
        res.raise_for_status()
        html = res.content.decode("euc-kr", errors="ignore")
        soup = BeautifulSoup(html, "html.parser")

        added = 0
        for a in soup.select("table.type_2 a.tltle"):
            m = re.search(r"code=(\d{6})", a.get("href", ""))
            if not m:
                continue
            code = m.group(1)
            name = a.get_text(strip=True)
            if not re.fullmatch(r"\d{5}0", code):
                continue
            if ETF_PREFIX_RE.search(name) or EXCLUDE_KW_RE.search(name):
                continue
            if code not in seen:
                seen.add(code)
                rows.append({"Code": code, "Name": name})
                added += 1
                if len(rows) >= limit:
                    return pd.DataFrame(rows)
        if added == 0:
            break
        time.sleep(0.1)

    return pd.DataFrame(rows)


def fetch_top_kospi_universe(limit: int = TOP_MARKETCAP_N) -> pd.DataFrame:
    df = pd.DataFrame()
    source_used = ""

    try:
        df = _fetch_from_naver_mobile_api(limit)
        if not df.empty:
            source_used = "네이버 모바일 API"
    except Exception as e:
        print(f"[WARN] 네이버 모바일 API 실패: {e}")

    if df.empty:
        try:
            df = _fetch_from_naver_pc_web(limit)
            if not df.empty:
                source_used = "네이버 PC 웹"
        except Exception as e:
            print(f"[WARN] 네이버 PC 웹 실패: {e}")

    if df.empty:
        for market in ("KOSPI", "KRX"):
            try:
                raw = fdr.StockListing(market)
                if raw is not None and not raw.empty:
                    if market == "KRX" and "Market" in raw.columns:
                        raw = raw[raw["Market"].astype(str).str.upper() == "KOSPI"]
                    code_col = "Code" if "Code" in raw.columns else "Symbol"
                    if "Marcap" in raw.columns:
                        raw = raw.sort_values("Marcap", ascending=False)
                    df = raw[[code_col, "Name"]].rename(columns={code_col: "Code"})
                    df["Code"] = df["Code"].astype(str).str.strip().str.zfill(6)
                    df["Name"] = df["Name"].astype(str).str.strip()
                    df = df[
                        df["Code"].str.fullmatch(r"\d{5}0")
                        & ~df["Name"].str.contains(ETF_PREFIX_RE, na=False)
                        & ~df["Name"].str.contains(EXCLUDE_KW_RE, na=False)
                    ].head(limit).reset_index(drop=True)
                    if not df.empty:
                        source_used = f"FDR({market})"
                        break
            except Exception as e:
                print(f"[WARN] FDR {market} 실패: {e}")

    if df.empty:
        try:
            url = (
                "https://kind.krx.co.kr/corpgeneral/corpList.do"
                "?method=download&searchType=13&marketType=stockMkt"
            )
            res = requests.get(url, headers={**COMMON_HEADERS, "Referer": "https://kind.krx.co.kr/"}, timeout=20)
            res.raise_for_status()
            raw = pd.read_html(io.BytesIO(res.content), encoding="euc-kr")[0]
            df = raw[["종목코드", "회사명"]].rename(columns={"종목코드": "Code", "회사명": "Name"})
            df["Code"] = df["Code"].astype(str).str.strip().str.zfill(6)
            df["Name"] = df["Name"].astype(str).str.strip()
            df = df[
                df["Code"].str.fullmatch(r"\d{5}0")
                & ~df["Name"].str.contains(ETF_PREFIX_RE, na=False)
                & ~df["Name"].str.contains(EXCLUDE_KW_RE, na=False)
            ].head(limit).reset_index(drop=True)
            if not df.empty:
                source_used = "KIND"
        except Exception as e:
            print(f"[WARN] KIND 실패: {e}")

    if df.empty:
        raise RuntimeError("코스피 시총 상위 종목 리스트 수집에 실패했습니다.")

    print(f"[INFO] 유니버스 수집 완료 ({source_used}): {len(df)}개")
    return df


# ==============================================================================
# 3. 시세 배치 다운로드 (코스피 지수 + 개별주)
# ==============================================================================
def download_market_data(codes: list[str], period: str = "6mo") -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    kospi = yf.download("^KS11", period=period, interval="1d", auto_adjust=False, progress=False)
    if isinstance(kospi.columns, pd.MultiIndex):
        kospi.columns = kospi.columns.get_level_values(0)
    kospi = kospi.dropna(subset=["Close"]).sort_index()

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
                    if len(sub) >= 60:
                        data_map[code] = sub
        elif len(chunk) == 1 and "Close" in raw.columns:
            sub = raw.dropna(subset=["Close"]).copy()
            if len(sub) >= 60:
                data_map[chunk[0]] = sub

        time.sleep(0.25)

    return kospi, data_map


# ==============================================================================
# 4. 외국인·기관 연속 순매수 조회 (네이버 모바일 JSON API 우선 3단계 폴백)
# ==============================================================================
def _parse_int_safe(val) -> int | None:
    if val is None:
        return None
    s = str(val).strip().replace(",", "").replace("+", "").replace(" ", "")
    if not s or s == "-":
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _calc_streak(vals: list[int]) -> int:
    cnt = 0
    for v in vals:
        if v > 0:
            cnt += 1
        else:
            break
    return cnt


def fetch_foreign_inst_streak(code: str) -> dict:
    f_vals, i_vals = [], []
    m_headers = {
        **COMMON_HEADERS,
        "Referer": f"https://m.stock.naver.com/domestic/stock/{code}/total",
        "Accept": "application/json, text/plain, */*",
    }

    # 1차: 네이버 모바일 JSON API (/trend)
    try:
        url = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=20&page=1"
        res = requests.get(url, headers=m_headers, timeout=10)
        if res.status_code == 200:
            data = res.json()
            items = data if isinstance(data, list) else (data.get("dealTrendInfos") or data.get("datas") or [])
            for row in items:
                fv = _parse_int_safe(
                    row.get("foreignerPureBuyQuant")
                    if "foreignerPureBuyQuant" in row
                    else row.get("foreignPureBuyQuant")
                )
                iv = _parse_int_safe(row.get("organPureBuyQuant"))
                if fv is not None and iv is not None:
                    f_vals.append(fv)
                    i_vals.append(iv)
    except Exception:
        pass

    # 2차 폴백: 네이버 모바일 JSON API (/integration -> dealTrendInfos)
    if not f_vals:
        try:
            url = f"https://m.stock.naver.com/api/stock/{code}/integration"
            res = requests.get(url, headers=m_headers, timeout=10)
            if res.status_code == 200:
                items = res.json().get("dealTrendInfos") or []
                for row in items:
                    fv = _parse_int_safe(
                        row.get("foreignerPureBuyQuant")
                        if "foreignerPureBuyQuant" in row
                        else row.get("foreignPureBuyQuant")
                    )
                    iv = _parse_int_safe(row.get("organPureBuyQuant"))
                    if fv is not None and iv is not None:
                        f_vals.append(fv)
                        i_vals.append(iv)
        except Exception:
            pass

    # 3차 폴백: 네이버 금융 PC 웹 (전체 table.type2 중 날짜 행 자동 탐색)
    if not f_vals:
        try:
            url = f"https://finance.naver.com/item/frgn.naver?code={code}"
            res = requests.get(url, headers={**COMMON_HEADERS, "Referer": "https://finance.naver.com/"}, timeout=10)
            html = res.content.decode("euc-kr", errors="ignore")
            soup = BeautifulSoup(html, "html.parser")
            for tbl in soup.select("table.type2"):
                tmp_f, tmp_i = [], []
                for tr in tbl.select("tr"):
                    tds = [td.get_text(strip=True) for td in tr.select("td")]
                    if len(tds) >= 7 and re.match(r"^\d{4}\.\d{2}\.\d{2}$", tds[0]):
                        iv = _parse_int_safe(tds[5])
                        fv = _parse_int_safe(tds[6])
                        if fv is not None and iv is not None:
                            tmp_i.append(iv)
                            tmp_f.append(fv)
                if tmp_f:
                    f_vals, i_vals = tmp_f, tmp_i
                    break
        except Exception:
            pass

    return {
        "f_streak": _calc_streak(f_vals),
        "i_streak": _calc_streak(i_vals),
        "f_5d_sum": sum(f_vals[:5]),
        "ok": len(f_vals) > 0,
    }


# ==============================================================================
# 5. 기술적 1차 필터 (RS + ATR + 2트랙 차트)
# ==============================================================================
def evaluate_swing10d(code: str, name: str, df: pd.DataFrame, kospi_close: pd.Series) -> dict | None:
    if df is None or len(df) < 60:
        return None

    df = df.sort_index().copy()
    req_cols = {"Open", "High", "Low", "Close", "Volume"}
    if not req_cols.issubset(df.columns):
        return None

    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(df) < 60:
        return None

    df["MA20"] = df["Close"].rolling(20).mean()
    df["Disp20"] = (df["Close"] / df["MA20"]) * 100.0
    df["Amount_Eok"] = (df["Close"] * df["Volume"]) / 1e8
    df["Avg20_Amt_Eok"] = df["Amount_Eok"].rolling(20).mean()
    df["Vol_Ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()
    df["Ret1D"] = df["Close"].pct_change() * 100.0

    prev_c = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_c).abs(),
        (df["Low"] - prev_c).abs(),
    ], axis=1).max(axis=1)
    df["ATR20_Pct"] = (tr.rolling(20).mean() / df["Close"]) * 100.0

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    df["MACD_Hist"] = macd - macd.ewm(span=9, adjust=False).mean()

    k_aligned = kospi_close.reindex(df.index).ffill()
    df["RS10"] = (df["Close"].pct_change(10) - k_aligned.pct_change(10)) * 100.0
    df["RS20"] = (df["Close"].pct_change(20) - k_aligned.pct_change(20)) * 100.0

    cur = df.iloc[-1]
    prev = df.iloc[-2]
    if pd.isna(cur["MA20"]) or pd.isna(cur["ATR20_Pct"]) or pd.isna(cur["RS20"]) or cur["Close"] <= 0:
        return None

    if float(cur["Avg20_Amt_Eok"]) < MIN_AVG_AMT_EOK or float(cur["ATR20_Pct"]) < MIN_ATR_PCT:
        return None

    open_p, high_p, low_p, close_p = (
        float(cur["Open"]), float(cur["High"]), float(cur["Low"]), float(cur["Close"])
    )
    rng = max(high_p - low_p, 1e-9)
    upper_wick = high_p - max(open_p, close_p)
    lower_wick = min(open_p, close_p) - low_p

    not_shooting = (upper_wick / rng) <= 0.45
    stop_candle = not_shooting and ((close_p >= open_p) or ((lower_wick / rng) >= 0.45))

    ma20_rising = float(cur["MA20"]) > float(df["MA20"].iloc[-6])
    macd_shrinking = (float(cur["MACD_Hist"]) < 0) and (float(cur["MACD_Hist"]) > float(prev["MACD_Hist"]))

    is_track_a = (
        (close_p > float(cur["MA20"]))
        and ma20_rising
        and (float(cur["RS20"]) >= 3.0)
        and (float(cur["RS10"]) >= 1.0)
        and (100.0 <= float(cur["Disp20"]) <= 108.0)
        and (float(cur["Vol_Ratio"]) >= 1.2)
        and stop_candle
    )
    is_track_b = (
        (float(cur["Disp20"]) <= 93.0)
        and macd_shrinking
        and stop_candle
    )
    is_strong_rs = (float(cur["RS20"]) >= 5.0) and (close_p > float(cur["MA20"])) and not_shooting

    track = None
    if is_track_a:
        track = "TrackA_추세탄력"
    elif is_track_b:
        track = "TrackB_이격반전"
    elif is_strong_rs:
        track = "관찰_강세RS"

    if track is None:
        return None

    return {
        "Date": str(df.index[-1].date()),
        "Code": code,
        "Name": name,
        "Track": track,
        "Close": int(round(close_p)),
        "Change_Pct": round(float(cur["Ret1D"]), 2),
        "Disp20": round(float(cur["Disp20"]), 2),
        "RS10": round(float(cur["RS10"]), 2),
        "RS20": round(float(cur["RS20"]), 2),
        "ATR20_Pct": round(float(cur["ATR20_Pct"]), 2),
        "Vol_Ratio": round(float(cur["Vol_Ratio"]), 2),
        "Amt20_Eok": round(float(cur["Avg20_Amt_Eok"]), 0),
        "Target_10pct": int(round(close_p * (1.0 + TAKE_PROFIT_PCT))),
        "Stop_5pct": int(round(close_p * (1.0 + STOP_LOSS_PCT))),
    }


# ==============================================================================
# 6. 이메일 포맷팅 및 발송 (시크릿 변수명 자동 호환)
# ==============================================================================
def format_report_text(
    kospi_close: float,
    kospi_chg: float,
    scanned_cnt: int,
    flow_ok_cnt: int,
    core_df: pd.DataFrame,
    all_df: pd.DataFrame,
) -> str:
    lines = [
        f"=== [코스피 10거래일(+10%/-5%) 스윙 종합 스캔] {TODAY_STR} ({TIME_STR}) ===",
        f"코스피 지수: {kospi_close:,.2f} ({kospi_chg:+.2f}%) | 스캔 대상: 시총 상위 보통주 {scanned_cnt}개",
        f"수급 API 수집 성공: {flow_ok_cnt}/{len(all_df)}개 | 기준: 거래대금 100억↑ · ATR {MIN_ATR_PCT}%↑ · 외인 {FOREIGN_CONSEC_DAYS}일↑",
        f"요약: [핵심 교집합(외인 {FOREIGN_CONSEC_DAYS}일↑)] {len(core_df)}건 | [1차 기술적 후보 전체] {len(all_df)}건",
        "",
    ]

    lines.append(f"[1] 핵심 매수 후보 (외국인 {FOREIGN_CONSEC_DAYS}거래일 이상 연속 순매수 교집합): {len(core_df)}건")
    if core_df.empty:
        lines.append("  · 해당 종목 없음 (외국인 지수 매도 구간 — 추격 자제 및 관찰군 참고)")
    else:
        for idx, r in enumerate(core_df.head(10).itertuples(), start=1):
            lines.append(
                f"  {idx}. [{r.Track}] {r.Name}({r.Code}) | {r.Close:,}원({r.Change_Pct:+.2f}%) | "
                f"점수:{r.Score:.1f} | 외인:{r.F_Streak}일연속 · 기관:{r.I_Streak}일연속"
            )
            lines.append(
                f"     RS20:{r.RS20:+.1f}%p | ATR:{r.ATR20_Pct:.1f}% | 이격:{r.Disp20:.1f}% | 거래량비:{r.Vol_Ratio:.2f}x | 평균대금:{r.Amt20_Eok:.0f}억"
            )
            lines.append(
                f"     운용(최대 {MAX_HOLD_DAYS}거래일): 목표익절(+10%) {r.Target_10pct:,}원 | 손절(-5%) {r.Stop_5pct:,}원"
            )
    lines.append("")

    top_watch = all_df.head(TOP_WATCH_N)
    lines.append(f"[2] 종합 스코어 상위 관찰군 (TOP {len(top_watch)} / 전체 {len(all_df)}건)")
    if top_watch.empty:
        lines.append("  · 해당 종목 없음")
    else:
        for idx, r in enumerate(top_watch.itertuples(), start=1):
            lines.append(
                f"  {idx}. [{r.Track}] {r.Name}({r.Code}) | {r.Close:,}원({r.Change_Pct:+.2f}%) | "
                f"점수:{r.Score:.1f} | 외인:{r.F_Streak}일 · 기관:{r.I_Streak}일 | "
                f"RS20:{r.RS20:+.1f}%p | ATR:{r.ATR20_Pct:.1f}% | 목표:{r.Target_10pct:,} / 손절:{r.Stop_5pct:,}"
            )

    lines.append("")
    lines.append("* 전체 후보 및 수급 상세는 첨부 CSV(kospi_swing10d_candidates.csv)에서 확인하세요.")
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
        raise RuntimeError("이메일 발송 시크릿이 비어 있습니다. GitHub Secrets 설정을 확인하세요.")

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
    print(f"[INFO] 코스피 10거래일 스윙 스캐너 시작 ({TODAY_STR} {TIME_STR})")
    universe = fetch_top_kospi_universe(TOP_MARKETCAP_N)
    kospi_df, ohlcv_map = download_market_data(universe["Code"].tolist(), period="6mo")

    kospi_close = float(kospi_df["Close"].iloc[-1])
    kospi_chg = float((kospi_df["Close"].iloc[-1] / kospi_df["Close"].iloc[-2] - 1.0) * 100.0)
    print(f"[INFO] 시세 수집 완료: {len(ohlcv_map)}개 (코스피 {kospi_close:,.2f}, {kospi_chg:+.2f}%)")

    raw_candidates = []
    for row in universe.itertuples():
        df_stock = ohlcv_map.get(row.Code)
        res = evaluate_swing10d(row.Code, row.Name, df_stock, kospi_df["Close"])
        if res is not None:
            raw_candidates.append(res)

    print(f"[INFO] 1차 기술적 필터 통과: {len(raw_candidates)}개 -> 네이버 모바일 API 수급 조회 시작")

    enriched = []
    flow_ok_cnt = 0
    for item in raw_candidates:
        streak = fetch_foreign_inst_streak(item["Code"])
        if streak["ok"]:
            flow_ok_cnt += 1
        f_s = streak["f_streak"]
        i_s = streak["i_streak"]

        score = 0.0
        if item["Track"].startswith("Track"):
            score += 35.0
        score += min(max(item["RS20"], 0.0), 20.0) * 1.5
        score += min(f_s, 5) * 6.0
        score += 5.0 if i_s >= 2 else 0.0

        item["F_Streak"] = f_s
        item["I_Streak"] = i_s
        item["F_5D_Vol"] = streak["f_5d_sum"]
        item["Score"] = round(score, 1)
        enriched.append(item)
        time.sleep(0.08)

    print(f"[INFO] 수급 API 수집 성공: {flow_ok_cnt}/{len(enriched)}개")

    cols = [
        "Date", "Track", "Code", "Name", "Score", "F_Streak", "I_Streak", "F_5D_Vol",
        "Close", "Change_Pct", "Disp20", "RS10", "RS20", "ATR20_Pct",
        "Vol_Ratio", "Amt20_Eok", "Target_10pct", "Stop_5pct",
    ]
    all_df = pd.DataFrame(enriched, columns=cols)
    if not all_df.empty:
        all_df = all_df.sort_values(["Score", "F_Streak", "RS20"], ascending=False).reset_index(drop=True)

    core_df = (
        all_df[all_df["F_Streak"] >= FOREIGN_CONSEC_DAYS].reset_index(drop=True)
        if not all_df.empty
        else pd.DataFrame(columns=cols)
    )

    csv_path = "kospi_swing10d_candidates.csv"
    if not all_df.empty:
        all_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    subject = (
        f"[코스피 10일스윙] {TODAY_STR} | "
        f"외인{FOREIGN_CONSEC_DAYS}일↑:{len(core_df)}건 · 전체:{len(all_df)}건"
    )
    body_text = format_report_text(kospi_close, kospi_chg, len(ohlcv_map), flow_ok_cnt, core_df, all_df)
    print(body_text)

    send_email(subject, body_text, csv_path if not all_df.empty else None)


if __name__ == "__main__":
    main()
