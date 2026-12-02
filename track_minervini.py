name: Daily S&P 500 Disparity Tracker

on:
  schedule:
    # 매주 월~금 UTC 21:30 (한국시간 화~토 오전 6:30, 장 마감 이후)
    - cron: "30 21 * * 1-5"
  workflow_dispatch: # 수동 실행 버튼 활성화

permissions:
  contents: write

jobs:
  track:
    runs-on: ubuntu-latest
    steps:
      - name: Check out repository
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: pip install -r requirements.txt

      - name: Run S&P 500 trackers
        run: |
          python track_sp500.py
          python track_minervini.py

      - name: Commit and push results
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "github-actions[bot]@users.noreply.github.com"
          git add data/
          git diff --staged --quiet || git commit -m "Update S&P 500 trackers ($(date +'%Y-%m-%d'))"
          git push
