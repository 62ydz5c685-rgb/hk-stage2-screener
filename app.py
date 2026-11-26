import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime

st.set_page_config(page_title="港股 7 分 Stage 2 選股器", layout="wide")

# ================= 策略參數 =================
TOP_N = 100
EXIT_LOW_DAYS = 20
MAX_DIST_LOW20 = 0.12
MAX_DIFF_50D = 0.15

HK_POOL = [
    "0700.HK","9988.HK","3690.HK","1810.HK","0388.HK","1299.HK","0005.HK","0941.HK","9618.HK","2318.HK",
    "0939.HK","1398.HK","3988.HK","0883.HK","0857.HK","0386.HK","9888.HK","9999.HK","1024.HK","2015.HK",
    "9868.HK","1211.HK","0175.HK","2269.HK","0981.HK","0992.HK","2382.HK","0285.HK","6690.HK","2331.HK",
    "2020.HK","1929.HK","0027.HK","1928.HK","0001.HK","0002.HK","0003.HK","0016.HK","0066.HK","0101.HK",
    "0267.HK","0288.HK","0291.HK","0669.HK","0688.HK","0762.HK","0823.HK","0960.HK","0968.HK","1038.HK",
    "1093.HK","1109.HK","1113.HK","1177.HK","1997.HK","2313.HK","2319.HK","2628.HK","3968.HK","9961.HK",
    "9992.HK","9633.HK","6862.HK","2899.HK","1818.HK","3993.HK","1919.HK","1801.HK","6160.HK","1347.HK",
    "0268.HK","0772.HK","2018.HK","0012.HK","0017.HK","0019.HK","0020.HK","0135.HK","0168.HK","0177.HK",
    "0241.HK","0270.HK","0293.HK","0316.HK","0322.HK","0358.HK","0384.HK","0390.HK","0425.HK","0522.HK",
    "0683.HK","0728.HK","0780.HK","0788.HK","0836.HK","0868.HK","0902.HK","0914.HK","0916.HK","0966.HK",
    "0991.HK","1044.HK","1088.HK","1193.HK","1209.HK","1288.HK","1336.HK","1378.HK","1658.HK","1766.HK",
    "1800.HK","1876.HK","1913.HK","2328.HK","2333.HK","2359.HK","2388.HK","2601.HK","2688.HK","3328.HK"
]

def calc_stock_metrics(df_d, ticker):
    df = df_d.dropna(subset=["Close", "Low", "Volume"]).copy()
    if len(df) < 255:
        return None

    c = df["Close"]
    ma50 = c.rolling(50).mean()
    ma150 = c.rolling(150).mean()
    ma200 = c.rolling(200).mean()
    ma200_prev = ma200.shift(22)
    min_52w = c.rolling(248).min()
    max_52w = c.rolling(248).max()

    score = (
        np.where(c > ma150, 0.5, 0) +
        np.where(c > ma200, 0.5, 0) +
        np.where(ma150 > ma200, 1.0, 0) +
        np.where((ma200 - ma200_prev) > 0, 1.0, 0) +
        np.where(ma50 > ma150, 0.5, 0) +
        np.where(ma50 > ma200, 0.5, 0) +
        np.where(c > ma50, 1.0, 0) +
        np.where((c / min_52w) > 1.3, 1.0, 0) +
        np.where((c / max_52w) > 0.75, 1.0, 0)
    )
    low_20_prev = df["Low"].rolling(EXIT_LOW_DAYS).min().shift(1)
    avg_turnover_30d = (df["Close"] * df["Volume"]).tail(30).mean()

    latest_c = float(c.iloc[-1])
    latest_low20 = float(low_20_prev.iloc[-1])
    latest_ma50 = float(ma50.iloc[-1])
    dist_low20 = (latest_c - latest_low20) / latest_c
    diff_50d = (latest_c - latest_ma50) / latest_ma50

    score_today = float(score[-1])
    score_yest = float(score[-2])
    is_buy = (
        score_today == 7.0 and
        score_yest == 7.0 and
        dist_low20 <= MAX_DIST_LOW20 and
        diff_50d <= MAX_DIFF_50D
    )
    is_sell = latest_c < latest_low20
    is_watch = (score_today == 7.0 and score_yest < 7.0 and dist_low20 <= MAX_DIST_LOW20 and diff_50d <= MAX_DIFF_50D)

    return {
        "代號": ticker,
        "收市價": round(latest_c, 2),
        "今日分數": score_today,
        "昨日分數": score_yest,
        "50D Diff (%)": round(diff_50d * 100, 2),
        "距20日低位 (%)": round(dist_low20 * 100, 2),
        "20日止損位": round(latest_low20, 2),
        "30日均成交(億)": round(avg_turnover_30d / 1e8, 2),
        "Buy": is_buy,
        "Watch": is_watch,
        "Sell": is_sell,
        "數據日期": df.index[-1].strftime("%Y-%m-%d")
    }

@st.cache_data(ttl=1800)  # 快取 30 分鐘，避免重複下載
def run_daily_scan(extra_tickers):
    all_tickers = list(dict.fromkeys(HK_POOL + extra_tickers))
    raw = yf.download(all_tickers, period="18mo", interval="1d", group_by="ticker", threads=True, progress=False)

    results = []
    for tk in all_tickers:
        try:
            df_tk = raw[tk] if len(all_tickers) > 1 else raw
            res = calc_stock_metrics(df_tk, tk)
            if res:
                results.append(res)
        except Exception:
            continue

    res_df = pd.DataFrame(results)
    # 選出 30 日平均成交額最高前 100 隻作為選股池
    top100_df = res_df[res_df["代號"].isin(HK_POOL)].sort_values("30日均成交(億)", ascending=False).head(TOP_N)
    return res_df, top100_df

# ================= 網頁介面 =================
st.title("🇭🇰 港股 Top 100・7 分 Stage 2 每日選股器")
st.caption("規則：連續兩日滿 7 分 + 距 20 日低位 ≤ 12% + 50D Diff ≤ 15%（低乖離優先）| 跌穿 20 日低位沽出")

# 側邊欄 / 頂部持倉設定
with st.expander("💼 設定我的現有持倉（最多 5 隻，用逗號分隔）", expanded=True):
    holdings_input = st.text_input(
        "輸入股票代號（例如：0700.HK, 2899.HK, 9992.HK）",
        value="0700.HK, 2899.HK"
    )
    col_btn1, col_btn2 = st.columns([1, 3])
    with col_btn1:
        if st.button("🔄 重新掃描最新數據"):
            st.cache_data.clear()

my_holdings = [x.strip().upper() for x in holdings_input.split(",") if x.strip()]
my_holdings = [x if x.endswith(".HK") else f"{x.zfill(4)}.HK" for x in my_holdings]

with st.spinner("正在雲端下載港股 Top 100 過去 18 個月數據並計算指標（約需 15-25 秒）..."):
    all_df, top100_df = run_daily_scan(my_holdings)

if top100_df.empty:
    st.error("暫時無法獲取數據，請稍後再試。")
    st.stop()

latest_date = top100_df["數據日期"].mode()[0]
st.info(f"📅 最新收市數據日期：**{latest_date}** ｜ 已掃描 30 日均成交最高 Top {len(top100_df)} 港股")

tab1, tab2, tab3 = st.tabs(["🟢 今日買入訊號", "💼 我的持倉監控", "👀 明日觀察名單"])

with tab1:
    buy_df = top100_df[top100_df["Buy"]].sort_values("50D Diff (%)", ascending=True)
    st.subheader(f"符合買入條件：{len(buy_df)} 隻（按 50D Diff 由細到大排序）")
    if buy_df.empty:
        st.warning("今日無股票同時符合「連續兩日滿 7 分 + 防高追條件」。")
    else:
        display_cols = ["代號", "收市價", "50D Diff (%)", "距20日低位 (%)", "20日止損位", "30日均成交(億)"]
        st.dataframe(buy_df[display_cols], use_container_width=True, hide_index=True)

with tab2:
    st.subheader("現有持倉止損檢查（收市跌穿 20 日低位即沽）")
    hold_df = all_df[all_df["代號"].isin(my_holdings)].copy()
    if hold_df.empty:
        st.write("未輸入有效持倉代號。")
    else:
        hold_df["狀態"] = np.where(hold_df["Sell"], "🔴 觸發沽出（跌穿20日低）", "🟢 安全持有")
        cols = ["代號", "狀態", "收市價", "20日止損位", "距20日低位 (%)", "今日分數", "50D Diff (%)"]
        st.dataframe(hold_df[cols], use_container_width=True, hide_index=True)

with tab3:
    watch_df = top100_df[top100_df["Watch"]].sort_values("50D Diff (%)", ascending=True)
    st.subheader(f"今日第 1 日滿 7 分（聽日維持 7 分即觸發買入）：{len(watch_df)} 隻")
    if watch_df.empty:
        st.write("今日無新增第 1 日滿 7 分嘅防高追候選股。")
    else:
        display_cols = ["代號", "收市價", "50D Diff (%)", "距20日低位 (%)", "20日止損位", "30日均成交(億)"]
        st.dataframe(watch_df[display_cols], use_container_width=True, hide_index=True)
