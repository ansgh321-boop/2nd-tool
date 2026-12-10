from pykrx import stock as pykrx_stock

def get_kospi_all_universe() -> pd.DataFrame:
    """pykrx를 이용해 코스피 보통주 전 종목 목록을 불러옵니다."""
    latest_date = pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y%m%d")
    tickers = []

    # 최근 영업일 기준으로 종목 코드 조회 (주말/공휴일 대비 최대 7일 거슬러 올라감)
    for delta in range(7):
        d_str = (pd.Timestamp.now(tz="Asia/Seoul") - pd.Timedelta(days=delta)).strftime("%Y%m%d")
        try:
            codes = pykrx_stock.get_market_ticker_list(d_str, market="KOSPI")
            if codes:
                tickers = codes
                break
        except Exception:
            continue

    if not tickers:
        raise RuntimeError("코스피 종목 목록 수집에 실패했습니다.")

    rows = []
    for code in tickers:
        code = str(code).zfill(6)
        if not code.endswith("0"):
            continue
        try:
            name = pykrx_stock.get_market_ticker_name(code)
        except Exception:
            name = code
        if not name or "스팩" in name:
            continue
        rows.append({
            "Code": code,
            "Ticker": f"{code}.KS",
            "Name": str(name).strip(),
            "Sector": "기타",
        })

    result = pd.DataFrame(rows).reset_index(drop=True)
    if result.empty:
        raise RuntimeError("코스피 종목 목록 수집에 실패했습니다.")

    print(f"코스피 보통주 전 종목 스캔 대상 로드 완료: 총 {len(result)}개")
    return result
