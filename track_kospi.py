from pykrx import stock as pykrx_stock

def get_kospi_all_universe() -> pd.DataFrame:
    """KRX KIND 상장법인 목록 다운로드(로그인 불필요)로 코스피 보통주 전 종목을 가져옵니다."""
    url = "https://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13&marketType=stockMkt"
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()

    tables = pd.read_html(StringIO(resp.text))
    if not tables:
        raise RuntimeError("KIND 상장법인 테이블을 찾지 못했습니다.")

    df = tables[0].copy()
    code_col = next((c for c in df.columns if "종목코드" in str(c) or "코드" in str(c)), None)
    name_col = next((c for c in df.columns if "회사명" in str(c) or "종목명" in str(c)), None)
    if not code_col or not name_col:
        raise RuntimeError(f"KIND 컬럼 매칭 실패: {list(df.columns)}")

    df["Code"] = df[code_col].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
    df["Name"] = df[name_col].astype(str).str.strip()

    # 보통주(코드 끝자리 '0')만 남기고 스팩 제외
    df = df[df["Code"].str.endswith("0") & (~df["Name"].str.contains("스팩", na=False))].copy()
    df = df.drop_duplicates(subset=["Code"]).reset_index(drop=True)

    if df.empty:
        raise RuntimeError("코스피 종목 목록 수집에 실패했습니다.")

    result = pd.DataFrame({
        "Code": df["Code"].values,
        "Ticker": (df["Code"] + ".KS").values,
        "Name": df["Name"].values,
        "Sector": ["기타"] * len(df),
    })

    print(f"코스피 보통주 전 종목 스캔 대상 로드 완료: 총 {len(result)}개")
    return result
        raise RuntimeError("코스피 종목 목록 수집에 실패했습니다.")

    print(f"코스피 보통주 전 종목 스캔 대상 로드 완료: 총 {len(result)}개")
    return result
