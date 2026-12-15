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
from io import StringIO
from email import encoders
from email.mime.base import MIMEBase
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# ==========================================
# 0. 스크리너 핵심 기준 설정
# ==========================================
MIN_PRICE = 10.0                  # 최소 주가 ($10 이상)
MIN_DOLLAR_VOL = 20_000_000       # 최소 일평균 거래대금 ($2,000만 이상)
R2K_GROWTH_TOP_N = 500            # 러셀 2000 성장주(IWO) 비중 상위 스캔 개수

# 선행 급등 & 박스권 조건 (쿨라메기 핵심 규칙)
MIN_PRIOR_MOVE_PCT = 30.0         # 최근 3개월(65일) 저점 대비 선행 급등 최소 폭 (+30% 이상)
MAX_BOX_RANGE_PCT = 15.0          # 최근 10일 횡보 박스권 최대 폭 (%)
MAX_VOL_RATIO_PCT = 90.0          # 50일 평균 대비 최근 5일 거래량 감소 기준 (%)
MIN_PIVOT_GAP_PCT = -7.0          # 10일 피벗 대비 최소 근접도 (%)

# 시장 신호등 연동 자동 모드 (🟢 상승장 vs 🔴 조정장)
GREEN_MIN_ADR_PCT = 3.0           # 🟢 초록불 시 최소 ADR (%) — 고탄력 성장주 집중
RED_MIN_ADR_PCT = 1.5             # 🔴 빨간불 시 최소 ADR (%) — M&A·초저변동 제외 관찰용
FORCE_GREEN_PRESET = False        # True 설정 시 빨간불이어도 초록불 기준(ADR 3.0%↑) 사전 테스트

# 방어 섹터 자동 제외 설정 (필수소비재도 빼려면 "Consumer Staples" 추가)
EXCLUDE_DEFENSIVE_SECTORS = True
DEFENSIVE_SECTORS = {"Health Care", "Utilities"}

CHUNK_SIZE = 150                  # yfinance 분할 다운로드 단위 (API 차단 방지)
TOP_N_CANDIDATES = 20             # 최종 출력·이메일 종목 수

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
    if not s or s.lower() in {"nan", "none", "unknown", "-"}:
        return "Other"

    low = s.lower()
    if any(k in low for k in ("health", "pharma", "biotech")):
        return "Health Care"
    if "utilit" in low:
        return "Utilities"
    if "tech" in low:
        return "Information Technology"
    if any(k in low for k in ("comm", "telecom")):
        return "Communication Services"
    if any(k in low for k in ("discretionary", "cyclical")):
        return "Consumer Discretionary"
    if any(k in low for k in ("staple", "consumer defensive")):
        return "Consumer Staples"
    if "financ" in low:
        return "Financials"
    if "industr" in low:
        return "Industrials"
    if "energy
