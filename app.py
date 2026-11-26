import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import time

st.set_page_config(page_title="港股精選 Top 100・7 分 Stage 2 選股器", layout="wide")

# ================= 策略參數 =================
TOP_N = 100
EXIT_LOW_DAYS = 20
MAX_DIST_LOW20 = 0.12
MAX_DIFF_50D = 0.15
BATCH_SIZE = 80

# 擴充版港股通活躍股底池 (約 350 隻大中型股，動態篩選 30 日均成交前 100 隻)
HK_POOL_EXPANDED = list(dict.fromkeys([
    # 核心一線主力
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
    "1800.HK","1876.HK","1913.HK","2328.HK","2333.HK","2359.HK","2388.HK","2601.HK","2688.HK","3328.HK",
    # 擴充中大型港股通活躍股 (資源、生科、消費、工業、金融、科技)
    "0004.HK","0006.HK","0008.HK","0011.HK","0014.HK","0023.HK","0038.HK","0069.HK","0081.HK","0083.HK",
    "0119.HK","0123.HK","0142.HK","0144.HK","0148.HK","0151.HK","0152.HK","0179.HK","0189.HK","0200.HK",
    "0220.HK","0257.HK","0272.HK","0286.HK","0297.HK","0303.HK","0308.HK","0317.HK","0323.HK","0338.HK",
    "0347.HK","0354.HK","0363.HK","0371.HK","0382.HK","0392.HK","0412.HK","0460.HK","0489.HK","0525.HK",
    "0546.HK","0548.HK","0551.HK","0552.HK","0570.HK","0576.HK","0586.HK","0590.HK","0598.HK","0604.HK",
    "0631.HK","0636.HK","0639.HK","0656.HK","0667.HK","0670.HK","0696.HK","0697.HK","0709.HK","0753.HK",
    "0763.HK","0777.HK","0787.HK","0817.HK","0819.HK","0853.HK","0855.HK","0856.HK","0867.HK","0880.HK",
    "0881.HK","0884.HK","0909.HK","0921.HK","0934.HK","0956.HK","0986.HK","0998.HK","1055.HK","1066.HK",
    "1070.HK","1071.HK","1072.HK","1099.HK","1112.HK","1114.HK","1128.HK","1133.HK","1138.HK","1157.HK",
    "1171.HK","1186.HK","1199.HK","1208.HK","1238.HK","1258.HK","1268.HK","1308.HK","1310.HK","1313.HK",
    "1316.HK","1339.HK","1357.HK","1359.HK","1368.HK","1385.HK","1415.HK","1448.HK","1478.HK","1513.HK",
    "1516.HK","1530.HK","1548.HK","1579.HK","1610.HK","1618.HK","1668.HK","1681.HK","1772.HK","1776.HK",
    "1787.HK","1797.HK","1798.HK","1816.HK","1821.HK","1833.HK","1877.HK","1880.HK","1882.HK","1888.HK",
    "1896.HK","1898.HK","1907.HK","1908.HK","1910.HK","1951.HK","1952.HK","1958.HK","1963.HK","1972.HK",
    "1999.HK","2005.HK","2009.HK","2038.HK","2057.HK","2096.HK","2126.HK","2155.HK","2158.HK","2162.HK",
    "2186.HK","2196.HK","2202.HK","2208.HK","2238.HK","2252.HK","2255.HK","2268.HK","2282.HK","2285.HK",
    "2314.HK","2338.HK","2343.HK","2357.HK","2367.HK","2380.HK","2386.HK","2400.HK","2418.HK","2423.HK",
    "2588.HK","2600.HK","2602.HK","2607.HK","2611.HK","2618.HK","2666.HK","2727.HK","2869.HK","2877.HK",
    "2883.HK","2888.HK","3311.HK","3320.HK","3323.HK","3331.HK","3347.HK","3360.HK","3606.HK","3618.HK",
    "3668.HK","3692.HK","3759.HK","3800.HK","3808.HK","3868.HK","3888.HK","3898.HK","3900.HK","3908.HK",
    "3918.HK","3933.HK","3958.HK","3969.HK","3983.HK","6030.HK","6060.HK","6066.HK","6078.HK","6098.HK",
    "6110.HK","6185.HK","6186.HK","6618.HK","6660.HK","6682.HK","6699.HK","6808.HK","6818.HK","6823.HK",
    "6837.HK","6855.HK","6865.HK","6881.HK","6886.HK","9626.HK","9668.HK","9690.HK","9696.HK","9698.HK",
    "9863.HK","9866.HK","9896.HK","9901.HK","9922.HK","9926.HK","9959.HK","9969.HK","9987.HK"
]))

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

    # 計算連續滿 7 分日數
    streak = 0
    for s in reversed(score):
        if s == 7.0:
            streak += 1
        else:
            break

    is_buy = (
        score_today == 7.0 and
        score_yest == 7.0 and
        dist_low20 <= MAX_DIST_LOW20 and
        diff_50d <= MAX_DIFF_50D
    )
    is_watch = (
        score_today == 7.0 and
        score_yest < 7.0 and
        dist_low20 <= MAX_DIST_LOW20 and
        diff_50d <= MAX_DIFF_50D
    )

    return {
        "代號": ticker,
        "收市價": round(latest_c, 2),
        "連續7分(日)": streak,
        "50D Diff (%)": round(diff_50d * 100, 2),
        "距20日低位 (%)": round(dist_low20 * 100, 2),
        "20日止損位": round(latest_low20, 2),
        "30日均成交(億)": round(avg_turnover_30d / 1e8, 2),
        "Buy": is_buy,
        "Watch": is_watch,
        "數據日期": df.index[-1].strftime("%Y-%m-%d")
    }

@st.cache_data(ttl=3600, show_spinner=False)  # 快取 1 小時，減少重複下載
def run_daily_scan():
    results = []
    total = len(HK_POOL_EXPANDED)
    progress_bar = st.progress(0, text=f"準備分批下載 {total} 隻港股通活躍股數據...")

    for i in range(0, total, BATCH_SIZE):
        batch = HK_POOL_EXPANDED[i:i + BATCH_SIZE]
        done = min(i + BATCH_SIZE, total)
        progress_bar.progress(done / total, text=f"正在下載及計算進度：{done} / {total} 隻...")

        try:
            raw = yf.download(
                batch,
                period="18mo",
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False
            )
            for tk in batch:
                try:
                    df_tk = raw[tk] if len(batch) > 1 else raw
                    res = calc_stock_metrics(df_tk, tk)
                    if res:
                        results.append(res)
                except Exception:
                    continue
        except Exception:
            pass

        if done < total:
            time.sleep(1.5)  # 避免觸發 Yahoo Finance 限流

    progress_bar.empty()

    res_df = pd.DataFrame(results)
    if res_df.empty:
        return res_df, 0

    valid_count = len(res_df)
    # 動態選出 30 日平均成交額最高前 100 隻
    top100_df = res_df.sort_values("30日均成交(億)", ascending=False).head(TOP_N)
    return top100_df, valid_count

# ================= 網頁介面 =================
st.title("🇭🇰 港股精選 Top 100・7 分 Stage 2 每日選股器")
st.caption("底池：~350 隻港股通動態篩前 100 成交 ｜ 規則：連續兩日滿 7 分 + 距 20 日低位 ≤ 12% + 50D Diff ≤ 15%（低乖離優先）")

if st.button("🔄 重新掃描最新數據"):
    st.cache_data.clear()
    st.rerun()

top100_df, valid_count = run_daily_scan()

if top100_df.empty:
    st.error("暫時無法獲取數據（可能觸發 Yahoo 暫時限流），請稍等 1 分鐘後再按重新掃描。")
    st.stop()

latest_date = top100_df["數據日期"].mode()[0]
st.info(f"📅 最新收市數據日期：**{latest_date}** ｜ 已從 **{valid_count}** 隻有效港股通股票中，動態篩出 30 日均成交最高 **Top {len(top100_df)}**")

tab1, tab2 = st.tabs(["🟢 今日買入訊號", "👀 明日觀察名單"])

with tab1:
    buy_df = top100_df[top100_df["Buy"]].sort_values("50D Diff (%)", ascending=True)
    st.subheader(f"符合買入條件：{len(buy_df)} 隻（按 50D Diff 由細到大排序）")
    if buy_df.empty:
        st.warning("今日無股票同時符合「連續兩日滿 7 分 + 防高追條件」。")
    else:
        display_cols = ["代號", "收市價", "連續7分(日)", "50D Diff (%)", "距20日低位 (%)", "20日止損位", "30日均成交(億)"]
        st.dataframe(buy_df[display_cols], use_container_width=True, hide_index=True)

with tab2:
    watch_df = top100_df[top100_df["Watch"]].sort_values("50D Diff (%)", ascending=True)
    st.subheader(f"今日第 1 日滿 7 分（聽日維持 7 分即觸發買入）：{len(watch_df)} 隻")
    if watch_df.empty:
        st.write("今日無新增第 1 日滿 7 分嘅防高追候選股。")
    else:
        display_cols = ["代號", "收市價", "50D Diff (%)", "距20日低位 (%)", "20日止損位", "30日均成交(億)"]
        st.dataframe(watch_df[display_cols], use_container_width=True, hide_index=True)
