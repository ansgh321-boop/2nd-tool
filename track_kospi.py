import io
import os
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

EXCLUDE_KEYWORDS = ("스팩", "리츠", "인프라", "선박투자", "부동산투자", "ETN", "ETF")


# ==============================================================================
# 2. 코스피 보통주 유니버스 수집 (다중 폴백)
# ==============================================================================
def fetch_kospi_universe() -> pd.DataFrame:
    df = pd.DataFrame()

    # 1차 시도: FinanceDataReader KOSPI
    try:
        raw = fdr.StockListing("KOSPI")
        if raw is not None and not raw.empty:
            code_col = "Code" if "Code" in raw.columns else "Symbol"
            df = raw[[code_col, "Name"]].rename(columns={code_col: "Code"})
    except Exception as e:
        print(f"[WARN] FDR KOSPI 조회 실패: {e}")

    # 2차 폴백: 한국거래소 KIND 상장법인목록
    if df.empty:
        try:
            url = (
                "https://kind.krx.co.kr/corpgeneral/corpList.do"
                "?method=download&searchType=13&marketType=stockMkt"
            )
            res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            res.raise_for_status()
            tables = pd.read_html(io.BytesIO(res.content), encoding="euc-kr")
            raw = tables[0]
            df = raw[["종목코드", "회사명"]].rename(columns={"종목코드": "Code", "회사명": "Name"})
        except Exception as e:
            print(f"[WARN] KIND KOSPI 조회 실패: {e}")

    if df.empty:
        raise RuntimeError("코스피 종목 리스트를 가져오지 못했습니다.")

    df["Code"] = df["Code"].astype(str).str.strip().str.zfill(6)
    df["Name"] = df["Name"].astype(str).str.strip()

    is_common = df["Code"].str.fullmatch(r"\d{5}0")
    is_not_excluded = ~df["Name"].str.contains("|".join(EXCLUDE_KEYWORDS), case=False, na=False)
    df = df[is_common & is_not_excluded].drop_duplicates(subset=["Code"]).reset_index(drop=True)
    return df


# ==============================================================================
# 3. yfinance 배치 시세 다운로드 (구버전/신버전 MultiIndex 모두 호환)
# ==============================================================================
def download_ohlcv_batch(codes: list
