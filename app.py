import datetime
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="港股精選 Top 100・7 分 Stage 2 選股器", layout="wide")

# ================= 固定參數與底池 =================
HK_TZ = ZoneInfo("Asia/Hong_Kong")
BATCH_SIZE = 80
AUTO_ADJUST = True  # 明確鎖定價格調整方式（True = 經派息及拆股調整）
POOL_LAST_UPDATED = "2026-11-26"
CACHE_VERSION = "v8.4"  # v8.4：Tab 2 新增「全底池持倉中」子分頁（顯示全底池所有持倉股，不限7分）

# 固定參考股票名單（359 隻，動態篩選近 30 日估算成交額前 Top N）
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
    "0004.HK","0006.HK","0008.HK","3750.HK","0014.HK","0023.HK","0038.HK","0069.HK","0081.HK","0083.HK",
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
    "9863.HK","9866.HK","9896.HK","9901.HK","9922.HK","9926.HK","9959.HK","9969.HK","9987.HK","0300.HK"
]))


# ================= 輔助函數 =================
def is_hk_market_open(now_hk: datetime.datetime | None = None) -> bool:
    """判斷現時是否處於港股交易時段（週一至五 09:30 - 16:10 HKT）"""
    now_hk = now_hk or datetime.datetime.now(HK_TZ)
    if now_hk.weekday() >= 5:
        return False
    t = now_hk.time()
    return datetime.time(9, 30) <= t <= datetime.time(16, 10)


def extract_ticker_df(raw: pd.DataFrame, ticker: str, batch_len: int) -> pd.DataFrame:
    """安全抽取單隻股票 DataFrame"""
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if ticker in raw.columns.get_level_values(0):
            df = raw[ticker].copy()
        elif ticker in raw.columns.get_level_values(-1):
            df = raw.xs(ticker, axis=1, level=-1).copy()
        else:
            return pd.DataFrame()
    else:
        df = raw.copy() if batch_len == 1 else pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def calc_stock_metrics(
    df_d: pd.DataFrame,
    ticker: str,
    today_date: datetime.date,
    market_open: bool,
    exclude_intraday: bool,
    max_diff_50d: float,
):
    required_cols = {"Open", "Close", "Volume"}
    if df_d.empty or not required_cols.issubset(df_d.columns):
        return None, "下載失敗或缺少必要欄位"

    df = df_d[["Open", "Close", "Volume"]].dropna().copy()
    if df.empty:
        return None, "無有效交易數據"

    # 盤中防護：若設定排除未完成日線，移除當日未收市 K 線
    if market_open and exclude_intraday:
        last_bar_date = pd.to_datetime(df.index[-1]).date()
        if last_bar_date == today_date:
            df = df.iloc[:-1]

    if len(df) < 255:
        return None, f"有效歷史數據不足（僅 {len(df)} 日，需至少 255 日）"

    c = df["Close"]
    ma50 = c.rolling(50).mean()
    ma150 = c.rolling(150).mean()
    ma200 = c.rolling(200).mean()
    ma200_prev = ma200.shift(22)
    min_52w = c.rolling(248).min()
    max_52w = c.rolling(248).max()

    score = pd.Series(
        np.where(c > ma150, 0.5, 0) +
        np.where(c > ma200, 0.5, 0) +
        np.where(ma150 > ma200, 1.0, 0) +
        np.where((ma200 - ma200_prev) > 0, 1.0, 0) +
        np.where(ma50 > ma150, 0.5, 0) +
        np.where(ma50 > ma200, 0.5, 0) +
        np.where(c > ma50, 1.0, 0) +
        np.where((c / min_52w) > 1.3, 1.0, 0) +
        np.where((c / max_52w) > 0.75, 1.0, 0),
        index=df.index,
    )

    diff_50d_series = (c - ma50) / ma50
    avg_turnover_raw = float((df["Close"] * df["Volume"]).tail(30).mean())

    latest_c = float(c.iloc[-1])
    diff_50d = float(diff_50d_series.iloc[-1])

    score_today = float(score.iloc[-1])
    score_yest = float(score.iloc[-2])
    score_prev2 = float(score.iloc[-3])

    # 計算連續滿 7 分有效數據日數
    streak = 0
    for s in reversed(score.values):
        if s == 7.0:
            streak += 1
        else:
            break

    # ================= 持倉狀態機（嚴格單一倉位循環，不設硬性止蝕） =================
    # 1. 買入：必須「冇持倉」+ 連續 2 日滿 7.0 分 + 高於 50 天線 <= 上限 -> 次日開市買入
    # 2. 持倉：鎖定買入價，期間絕不重複觸發新買入
    # 3. 賣出：必須「持倉中」+ 連續 2 日 < 6.0 分 -> 平倉，狀態重置為「冇持倉」
    n = len(df)
    is_holding = False
    current_entry_price = np.nan
    current_entry_dt = None
    bought_today = False
    exited_today = False
    exit_entry_price = np.nan
    exit_entry_dt = None

    scores_arr = score.values
    diffs_arr = diff_50d_series.values
    opens_arr = df["Open"].values
    dates_idx = pd.to_datetime(df.index)

    for i in range(1, n):
        s_curr = scores_arr[i]
        s_prev = scores_arr[i - 1]
        diff_curr = diffs_arr[i]

        if is_holding:
            # 賣出條件：持倉中且連續 2 日 < 6.0 分
            if s_curr < 6.0 and s_prev < 6.0:
                is_holding = False
                if i == n - 1:
                    exited_today = True
                    exit_entry_price = current_entry_price
                    exit_entry_dt = current_entry_dt
                current_entry_price = np.nan
                current_entry_dt = None
        else:
            # 買入條件：冇持倉 + 連續 2 日 == 7.0 分 + 乖離合格
            if (
                s_curr == 7.0
                and s_prev == 7.0
                and pd.notna(diff_curr)
                and diff_curr <= max_diff_50d
            ):
                is_holding = True
                if i == n - 1:
                    bought_today = True
                    current_entry_price = np.nan
                    current_entry_dt = None
                else:
                    current_entry_price = float(opens_arr[i + 1])
                    current_entry_dt = dates_idx[i + 1]

    # ================= 決定 5 種明確狀態 =================
    entry_price = np.nan
    entry_diff_pct = np.nan
    entry_date_str = "—"
    holding_days = np.nan

    if bought_today:
        status = "🆕 今日首次買入"
        buy_note = "✅ 新買入訊號（待明日開市）"
        entry_date_str = "待明日開市"
    elif is_holding:
        status = "📦 持倉中"
        buy_note = "📦 持有中（勿重複買入）"
        entry_price = current_entry_price
        if current_entry_dt is not None:
            entry_date_str = current_entry_dt.strftime("%Y-%m-%d")
            holding_days = int((dates_idx[-1] - current_entry_dt).days)
        if pd.notna(entry_price) and entry_price > 0:
            entry_diff_pct = ((latest_c - entry_price) / entry_price) * 100.0
    elif exited_today:
        status = "📉 觸發賣出"
        buy_note = "📉 賣出離場（連跌2日<6分）"
        entry_price = exit_entry_price
        if exit_entry_dt is not None:
            entry_date_str = exit_entry_dt.strftime("%Y-%m-%d")
            holding_days = int((dates_idx[-1] - exit_entry_dt).days)
        if pd.notna(entry_price) and entry_price > 0:
            entry_diff_pct = ((latest_c - entry_price) / entry_price) * 100.0
    elif score_today == 7.0:
        if score_yest < 7.0:
            status = "👀 觀察名單"
            buy_note = "👀 觀察（乖離過高）" if diff_50d > max_diff_50d else "👀 觀察（價位合適）"
        else:
            status = "🚀 強勢偏離"
            buy_note = "🚀 強勢（乖離過高・未開倉）"
            # 冇持倉但連 2 日滿 7 分：補齊第 2 日滿 7 分次日開市參考價與現價差
            if streak >= 2:
                idx_2nd = n - streak + 1
                if idx_2nd >= n - 1:
                    entry_date_str = "待明日開市"
                else:
                    ref_px = float(opens_arr[idx_2nd + 1])
                    entry_date_str = dates_idx[idx_2nd + 1].strftime("%Y-%m-%d")
                    entry_price = ref_px
                    if ref_px > 0:
                        entry_diff_pct = ((latest_c - ref_px) / ref_px) * 100.0
    else:
        status = "未符合"
        buy_note = "—"

    return {
        "代號": ticker,
        "狀態": status,
        "買入備注": buy_note,
        "前日評分": round(score_prev2, 1),
        "昨日評分": round(score_yest, 1),
        "最新評分": round(score_today, 1),
        "收市價": round(latest_c, 2),
        "買入日期": entry_date_str,
        "買入價(訊號次日開市)": round(entry_price, 2) if pd.notna(entry_price) else np.nan,
        "現價較買入價 (%)": round(entry_diff_pct, 2) if pd.notna(entry_diff_pct) else np.nan,
        "已持股日數": holding_days,
        "連續7分有效日數": streak,
        "高於50天線 (%)": round(diff_50d * 100, 2),
        "30日估算均成交(億)": round(avg_turnover_raw / 1e8, 2),
        "個股最後數據日期": dates_idx[-1].strftime("%Y-%m-%d"),
        "_avg_turnover_raw": avg_turnover_raw,
        "_is_7pt": bool(score_today == 7.0),
        "_is_exited_today": exited_today,
    }, None


@st.cache_data(ttl=3600, show_spinner=False)
def run_daily_scan(
    top_n: int,
    max_diff_50d: float,
    exclude_intraday: bool,
    cache_version: str = CACHE_VERSION,
):
    now_hk = datetime.datetime.now(HK_TZ)
    read_time_str = now_hk.strftime("%Y-%m-%d %H:%M:%S")
    today_date = now_hk.date()
    market_open = is_hk_market_open(now_hk)

    # 1) 下載 2800.HK 計算 200 天線大市指標（純參考不鎖倉）
    progress_bar = st.progress(0, text="正在下載 2800.HK 大市指標數據...")
    bench_info = {"ok": False, "close": np.nan, "ma200": np.nan, "diff_pct": np.nan, "date": "—"}
    try:
        raw_b = yf.download("2800.HK", period="2y", interval="1d", auto_adjust=AUTO_ADJUST, progress=False)
        df_b = extract_ticker_df(raw_b, "2800.HK", 1)
        if not df_b.empty and "Close" in df_b.columns:
            df_b = df_b[["Close"]].dropna()
            df_b.index = pd.to_datetime(df_b.index).tz_localize(None)
            if market_open and exclude_intraday and df_b.index[-1].date() == today_date:
                df_b = df_b.iloc[:-1]
            if len(df_b) >= 200:
                last_c = float(df_b["Close"].iloc[-1])
                last_ma = float(df_b["Close"].rolling(200).mean().iloc[-1])
                bench_info = {
                    "ok": bool(last_c > last_ma),
                    "close": round(last_c, 2),
                    "ma200": round(last_ma, 2),
                    "diff_pct": round((last_c - last_ma) / last_ma * 100.0, 2),
                    "date": df_b.index[-1].strftime("%Y-%m-%d"),
                }
    except Exception:
        pass

    # 2) 分批下載 359 隻參考名單
    results = []
    skipped = []
    total = len(HK_POOL_EXPANDED)

    for i in range(0, total, BATCH_SIZE):
        batch = HK_POOL_EXPANDED[i:i + BATCH_SIZE]
        done = min(i + BATCH_SIZE, total)
        progress_bar.progress(done / total, text=f"正在下載及計算進度：{done} / {total} 隻...")

        try:
            raw = yf.download(
                batch,
                period="2y",
                interval="1d",
                group_by="ticker",
                auto_adjust=AUTO_ADJUST,
                threads=True,
                progress=False,
            )
            for tk in batch:
                try:
                    df_tk = extract_ticker_df(raw, tk, len(batch))
                    res, err_reason = calc_stock_metrics(
                        df_tk,
                        tk,
                        today_date=today_date,
                        market_open=market_open,
                        exclude_intraday=exclude_intraday,
                        max_diff_50d=max_diff_50d,
                    )
                    if res:
                        results.append(res)
                    else:
                        skipped.append({"代號": tk, "原因": err_reason})
                except Exception as e:
                    skipped.append({"代號": tk, "原因": f"處理異常：{e}"})
        except Exception as e:
            for tk in batch:
                skipped.append({"代號": tk, "原因": f"批次下載失敗：{e}"})

        if done < total:
            time.sleep(1.5)  # 避免觸發 Yahoo Finance 限流

    progress_bar.empty()

    res_df = pd.DataFrame(results)
    is_intraday_warning = market_open and (not exclude_intraday)

    if res_df.empty:
        return res_df, res_df, bench_info, 0, 0, 0.0, skipped, is_intraday_warning, read_time_str

    # 依原始估算成交額排序並標註全底池成交額排名
    res_df = res_df.sort_values("_avg_turnover_raw", ascending=False).reset_index(drop=True)
    res_df["成交額排名"] = res_df.index + 1

    valid_count = len(res_df)
    pool_7pt_count = int(res_df["_is_7pt"].sum())
    pool_7pt_pct = round((pool_7pt_count / valid_count) * 100.0, 1) if valid_count > 0 else 0.0

    top_df = res_df.head(top_n).copy()
    return top_df, res_df, bench_info, valid_count, pool_7pt_count, pool_7pt_pct, skipped, is_intraday_warning, read_time_str


# ================= 側邊欄設定 =================
with st.sidebar:
    st.header("⚙️ 篩選與數據設定")
    exclude_intraday = st.checkbox(
        "盤中自動排除未收市日線（建議開啟）",
        value=True,
        help="交易時段內移除當日未完成 K 線，確保以已完成收市價計算訊號。",
    )
    top_n = st.number_input("動態篩選成交額 Top N", min_value=20, max_value=360, value=100, step=10)
    max_diff_50d_pct = st.slider(
        "買入防高追條件：高於 50 天線上限 (%)",
        min_value=5,
        max_value=30,
        value=15,
        step=1,
        help="超出此上限仍會顯示於強勢偏離名單，但不會開倉。",
    )

    if st.button("🔄 清除快取並重新掃描", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ================= 主網頁介面 =================
st.title("🇭🇰 港股精選 Top 100・7 分 Stage 2 每日選股器")
st.caption(
    f"底池：固定 {len(HK_POOL_EXPANDED)} 隻參考名單（更新於 {POOL_LAST_UPDATED}）動態篩近 30 日估算成交前 {int(top_n)} 名 ｜ "
    f"買入：冇持倉＋連2日滿7分＋高於50天線 ≤ {max_diff_50d_pct}%（次日開市買入） ｜ "
    f"賣出：持倉中＋連2日低於6分"
)

(
    top_df,
    full_df,
    bench_info,
    valid_count,
    pool_7pt_count,
    pool_7pt_pct,
    skipped_records,
    is_intraday_warning,
    read_time_str,
) = run_daily_scan(
    top_n=int(top_n),
    max_diff_50d=max_diff_50d_pct / 100.0,
    exclude_intraday=exclude_intraday,
    cache_version=CACHE_VERSION,
)

if top_df.empty:
    st.error("暫時無法獲取數據（可能觸發 Yahoo 暫時限流），請稍等 1 分鐘後再按側邊欄重新掃描。")
    st.stop()

if is_intraday_warning:
    st.warning("⚠️ 現為港股盤中未收市數據，價格、估算成交額排名及篩選訊號可能隨時改變。")

mode_date = top_df["個股最後數據日期"].mode()[0]
st.info(
    f"📅 Top {len(top_df)} 最常見數據日期：**{mode_date}**（每隻股票獨立日期見下表） ｜ "
    f"系統讀取時間：**{read_time_str} HKT** ｜ "
    f"有效股票：**{valid_count} / {len(HK_POOL_EXPANDED)}** 隻 ｜ "
    f"資料來源：Yahoo Finance (`auto_adjust={AUTO_ADJUST}`)"
)

# ================= 🚦 大市指標：只用 2800.HK vs 200 天線 =================
st.subheader("🚦 大市指標（2800.HK 盈富基金 vs 200 天線）")
light_col1, light_col2, light_col3 = st.columns([1, 1, 2.2])

with light_col1:
    st.metric(
        label=f"2800.HK 收市價 ({bench_info['date']})",
        value=f"{bench_info['close']}" if pd.notna(bench_info["close"]) else "N/A",
        delta=f"距200天線 {bench_info['diff_pct']:+.2f}%" if pd.notna(bench_info["diff_pct"]) else None,
    )

with light_col2:
    st.metric(
        label="2800.HK 200 天線",
        value=f"{bench_info['ma200']}" if pd.notna(bench_info["ma200"]) else "N/A",
        help="盈富基金 200 日簡單移動平均線（純作大市趨勢參考，不鎖倉）。",
    )

with light_col3:
    if pd.isna(bench_info["close"]):
        st.warning("⚠️ 暫時未能獲取 2800.HK 數據。")
    elif bench_info["ok"]:
        st.success(
            f"🟢 **綠燈：大市企穩 200 天線以上（+{bench_info['diff_pct']:.2f}%）**\n\n"
            f"大市處於長期上升趨勢，適合按紀律執行 Stage 2 買入訊號（純參考，不鎖倉）。"
        )
    else:
        st.error(
            f"🔴 **紅燈：大市跌穿 200 天線（{bench_info['diff_pct']:.2f}%）**\n\n"
            f"大市處於弱勢區間，突破失敗率較高，建議謹慎控制注碼或暫緩追高（純參考，不鎖倉）。"
        )

st.divider()

# ================= 分類整理 =================
status_priority = {
    "🆕 今日首次買入": 1,
    "📦 持倉中": 2,
    "🚀 強勢偏離": 3,
    "👀 觀察名單": 4,
    "📉 觸發賣出": 5,
}

# Top N 各分類
buy_new_df = top_df[top_df["狀態"] == "🆕 今日首次買入"].sort_values("高於50天線 (%)", ascending=True)
holding_df = top_df[top_df["狀態"] == "📦 持倉中"].sort_values(
    by=["最新評分", "現價較買入價 (%)"], ascending=[False, False]
)
extended_df = top_df[top_df["狀態"] == "🚀 強勢偏離"].sort_values("連續7分有效日數", ascending=False)
watch_df = top_df[top_df["狀態"] == "👀 觀察名單"].sort_values("高於50天線 (%)", ascending=True)

# Top N 所有最新滿 7 分股票（不論是否持倉）
all_7pt_df = top_df[top_df["_is_7pt"]].copy()
all_7pt_df["_sort_priority"] = all_7pt_df["狀態"].map(status_priority).fillna(9)
all_7pt_df = all_7pt_df.sort_values(
    by=["_sort_priority", "高於50天線 (%)"], ascending=[True, True]
).drop(columns=["_sort_priority"])

# 全底池所有最新滿 7 分股票（不限 Top N）
pool_all_7pt_df = full_df[full_df["_is_7pt"]].copy()
pool_all_7pt_df["_sort_priority"] = pool_all_7pt_df["狀態"].map(status_priority).fillna(9)
pool_all_7pt_df = pool_all_7pt_df.sort_values(
    by=["_sort_priority", "成交額排名"], ascending=[True, True]
).drop(columns=["_sort_priority"])

# 全底池今日首次買入 / 持倉中
pool_buy_new_df = full_df[full_df["狀態"] == "🆕 今日首次買入"].sort_values(
    by=["成交額排名", "高於50天線 (%)"], ascending=[True, True]
)
pool_holding_df = full_df[full_df["狀態"] == "📦 持倉中"].sort_values(
    by=["最新評分", "現價較買入價 (%)"], ascending=[False, False]
)
pool_buy_new_count = len(pool_buy_new_df)
pool_holding_count = len(pool_holding_df)

# 賣出訊號（持倉中且今日剛連跌 2 日低於 6 分）
exit_top_df = top_df[
    top_df["_is_exited_today"] & top_df["買入價(訊號次日開市)"].notna()
].sort_values(by=["最新評分", "成交額排名"], ascending=[True, True])

exit_pool_df = full_df[
    full_df["_is_exited_today"] & full_df["買入價(訊號次日開市)"].notna()
].sort_values(by=["最新評分", "成交額排名"], ascending=[True, True])

# 頂部指標卡
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("🆕 今日首次買入", f"{len(buy_new_df)} / {pool_buy_new_count}", help="Top N 數量 / 全底池數量（冇持倉剛觸發買入）")
m2.metric("📦 持倉中", f"{len(holding_df)} / {pool_holding_count}", help="Top N 數量 / 全底池數量（已開倉未平倉，含 6.0~7.0 分）")
m3.metric("👀 觀察名單（第1日）", len(watch_df))
m4.metric("🚀 強勢偏離（未開倉）", len(extended_df))
m5.metric("📉 賣出訊號（連跌2日<6分）", f"{len(exit_top_df)} / {len(exit_pool_df)}", help="Top N 數量 / 全底池數量")

# 主分頁
tab1, tab2, tab3, tab4 = st.tabs([
    f"🔥 Top {len(top_df)} 買入與持倉 ({len(buy_new_df)} 新買 / {len(holding_df)} 持倉)",
    f"🌐 全底池買入與持倉 ({len(pool_buy_new_df)} 新買 / {len(pool_holding_df)} 持倉 / {len(pool_all_7pt_df)} 滿7分)",
    f"👀 觀察名單 ({len(watch_df)})",
    f"📉 賣出訊號：連跌2日低於6分 ({len(exit_top_df)} / {len(exit_pool_df)})",
])

buy_new_cols = [
    "代號", "狀態", "最新評分", "買入備注", "收市價", "高於50天線 (%)",
    "連續7分有效日數", "30日估算均成交(億)", "個股最後數據日期"
]
pool_buy_new_cols = [
    "成交額排名", "代號", "狀態", "最新評分", "買入備注", "收市價", "高於50天線 (%)",
    "連續7分有效日數", "30日估算均成交(億)", "個股最後數據日期"
]
holding_cols = [
    "代號", "狀態", "最新評分", "買入日期", "買入價(訊號次日開市)", "收市價",
    "現價較買入價 (%)", "已持股日數", "連續7分有效日數", "高於50天線 (%)", "30日估算均成交(億)", "個股最後數據日期"
]
pool_holding_cols = [
    "成交額排名", "代號", "狀態", "最新評分", "買入日期", "買入價(訊號次日開市)", "收市價",
    "現價較買入價 (%)", "已持股日數", "連續7分有效日數", "高於50天線 (%)", "30日估算均成交(億)", "個股最後數據日期"
]
ext_cols = [
    "代號", "狀態", "最新評分", "買入備注", "買入日期", "買入價(訊號次日開市)", "收市價",
    "現價較買入價 (%)", "連續7分有效日數", "高於50天線 (%)", "30日估算均成交(億)", "個股最後數據日期"
]
display_7pt_cols = [
    "代號", "狀態", "最新評分", "買入備注", "收市價", "買入日期", "買入價(訊號次日開市)", "現價較買入價 (%)",
    "已持股日數", "連續7分有效日數", "高於50天線 (%)", "30日估算均成交(億)", "個股最後數據日期"
]
pool_7pt_cols = [
    "成交額排名", "代號", "狀態", "最新評分", "買入備注", "收市價", "買入日期", "買入價(訊號次日開市)", "現價較買入價 (%)",
    "已持股日數", "連續7分有效日數", "高於50天線 (%)", "30日估算均成交(億)", "個股最後數據日期"
]
watch_cols = [
    "代號", "最新評分", "買入備注", "收市價", "高於50天線 (%)", "30日估算均成交(億)", "個股最後數據日期"
]
exit_cols = [
    "成交額排名", "代號", "前日評分", "昨日評分", "最新評分",
    "買入日期", "買入價(訊號次日開市)", "收市價", "現價較買入價 (%)", "已持股日數",
    "高於50天線 (%)", "30日估算均成交(億)", "個股最後數據日期"
]
exit_rename = {
    "買入價(訊號次日開市)": "當時買入價",
    "收市價": "參考賣出價(收市)",
    "現價較買入價 (%)": "賣出較買入價 (%)",
}

with tab1:
    st.subheader(
        f"Top {len(top_df)} 策略狀態：🆕 今日首次買入 {len(buy_new_df)} 隻 ｜ "
        f"📦 持倉中 {len(holding_df)} 隻 ｜ 🚀 強勢偏離 {len(extended_df)} 隻 ｜ "
        f"最新滿 7 分共 {len(all_7pt_df)} 隻"
    )
    sub_new, sub_hold, sub_ext, sub_all7 = st.tabs([
        f"🆕 今日首次買入 ({len(buy_new_df)})",
        f"📦 持倉中 ({len(holding_df)})",
        f"🚀 強勢偏離 ({len(extended_df)})",
        f"全部 7 分 ({len(all_7pt_df)})",
    ])
    with sub_new:
        st.caption("條件：原本「冇持倉」，今日剛滿連續 2 日 7 分且乖離合格。今日收市確認訊號，待明日開市買入。")
        if buy_new_df.empty:
            st.write("今日 Top N 沒有新觸發嘅買入訊號。")
        else:
            st.dataframe(buy_new_df[buy_new_cols], use_container_width=True, hide_index=True)

    with sub_hold:
        st.caption("條件：之前已開倉且尚未觸發連續 2 日 < 6 分賣出（包含目前評分暫回落至 6.0 / 6.5 分之持倉股，期間不會重複買入）。")
        if holding_df.empty:
            st.write("目前 Top N 沒有持倉中嘅股票。")
        else:
            st.dataframe(holding_df[holding_cols], use_container_width=True, hide_index=True)

    with sub_ext:
        st.caption(f"條件：目前「冇持倉」，連續 ≥ 2 日滿 7 分，但高於 50 天線超過 {max_diff_50d_pct}% 上限而未開倉（已附上第 2 日滿 7 分次日開市參考價對比）。")
        if extended_df.empty:
            st.write("目前 Top N 沒有強勢偏離（未開倉）股票。")
        else:
            st.dataframe(extended_df[ext_cols], use_container_width=True, hide_index=True)

    with sub_all7:
        if all_7pt_df.empty:
            st.warning("目前 Top N 中沒有 7 分股票。")
        else:
            st.dataframe(all_7pt_df[display_7pt_cols], use_container_width=True, hide_index=True)

with tab2:
    st.subheader(
        f"全底池（{valid_count} 隻有效股）：🆕 今日首次買入 {len(pool_buy_new_df)} 隻 ｜ "
        f"📦 持倉中 {len(pool_holding_df)} 隻 ｜ "
        f"最新滿 7 分共 {len(pool_all_7pt_df)} 隻（佔 {pool_7pt_pct:.1f}%）"
    )
    sub_pool_new, sub_pool_hold, sub_pool_all7 = st.tabs([
        f"🆕 全底池今日首次買入 ({len(pool_buy_new_df)})",
        f"📦 全底池持倉中 ({len(pool_holding_df)})",
        f"🌐 全部 7 分股 ({len(pool_all_7pt_df)})",
    ])
    with sub_pool_new:
        st.caption(
            f"條件：不限 Top {len(top_df)} 成交額，全底池中原本「冇持倉」、今日剛滿連續 2 日 7 分且高於 50 天線 ≤ {max_diff_50d_pct}% 之股票（按成交額排名排序）。"
        )
        if pool_buy_new_df.empty:
            st.write("今日全底池沒有新觸發嘅買入訊號。")
        else:
            st.dataframe(pool_buy_new_df[pool_buy_new_cols], use_container_width=True, hide_index=True)

    with sub_pool_hold:
        st.caption(
            f"條件：不限 Top {len(top_df)} 成交額，全底池中所有已開倉且尚未觸發連續 2 日 < 6 分賣出之股票（包含目前評分暫回落至 6.0 / 6.5 分之持倉股，期間不會重複買入）。"
        )
        if pool_holding_df.empty:
            st.write("目前全底池沒有持倉中嘅股票。")
        else:
            st.dataframe(pool_holding_df[pool_holding_cols], use_container_width=True, hide_index=True)

    with sub_pool_all7:
        st.caption(
            f"列出全部 {valid_count} 隻有效股票中，最新一個交易日滿 7 分嘅所有股票（不受 Top {len(top_df)} 成交額限制，並附帶全底池成交額排名）。"
        )
        if pool_all_7pt_df.empty:
            st.warning("目前全底池沒有最新滿 7 分嘅股票。")
        else:
            st.dataframe(pool_all_7pt_df[pool_7pt_cols], use_container_width=True, hide_index=True)

with tab3:
    st.subheader(f"觀察名單：{len(watch_df)} 隻")
    st.caption(
        f"說明：目前「冇持倉」，且最新一個有效交易日第 1 日滿 7 分。下一個有效交易日維持 7 分並符合防高追條件"
        f"（高於 50 天線 ≤ {max_diff_50d_pct}%），就會進入「🆕 今日首次買入」。"
    )
    if watch_df.empty:
        st.write("今日無新增第 1 日滿 7 分嘅候選股。")
    else:
        st.dataframe(watch_df[watch_cols], use_container_width=True, hide_index=True)

with tab4:
    st.subheader(f"賣出訊號（今日剛連跌 2 日低於 6 分）：Top {len(top_df)} 有 {len(exit_top_df)} 隻 ｜ 全底池共 {len(exit_pool_df)} 隻")
    st.caption(
        "賣出條件：原本處於「📦 持倉中」，且昨日及最新交易日剛連續兩日評分 < 6.0 分即平倉離場。"
        "平倉後狀態重置為「冇持倉」，之後再出現連 2 日 7 分先會重新開倉。"
    )
    sub_b6_top, sub_b6_pool = st.tabs([
        f"Top {len(top_df)} ({len(exit_top_df)})",
        f"全底池 ({len(exit_pool_df)})",
    ])
    with sub_b6_top:
        if exit_top_df.empty:
            st.write(f"今日 Top {len(top_df)} 中沒有觸發賣出訊號嘅股票。")
        else:
            st.dataframe(
                exit_top_df[exit_cols].rename(columns=exit_rename),
                use_container_width=True,
                hide_index=True,
            )
    with sub_b6_pool:
        if exit_pool_df.empty:
            st.write("今日全底池沒有觸發賣出訊號嘅股票。")
        else:
            st.dataframe(
                exit_pool_df[exit_cols].rename(columns=exit_rename),
                use_container_width=True,
                hide_index=True,
            )

# 匯出完整 Top N CSV
export_df = top_df.drop(columns=["_avg_turnover_raw", "_is_7pt", "_is_exited_today"], errors="ignore")
st.download_button(
    label=f"⬇️ 匯出 Top {len(top_df)} 完整結果 (CSV)",
    data=export_df.to_csv(index=False).encode("utf-8-sig"),
    file_name=f"hk_stage2_top{len(top_df)}_{datetime.datetime.now(HK_TZ).strftime('%Y%m%d')}.csv",
    mime="text/csv",
)

# 異常 / 被排除股票清單
with st.expander(f"📋 本次掃描被排除 / 下載失敗股票清單（{len(skipped_records)} 隻）"):
    if skipped_records:
        st.dataframe(pd.DataFrame(skipped_records), use_container_width=True, hide_index=True)
    else:
        st.write("名單內全部股票均成功下載並通過基本數據檢查。")

# 策略規則與數據限制說明
with st.expander("ℹ️ 策略規則、計算方式與風險提示"):
    st.markdown(
        f"""
- **策略定位**：本工具為簡化版 Stage 2 均線趨勢篩選器，僅作建立觀察名單之第一步，不包含相對強度（RS）排名、VCP 波幅收縮、放量突破、個股基本面或行業集中度控制，亦不構成投資建議。
- **大市指標**：以 `2800.HK`（盈富基金）收市價與 200 天線位置作大市趨勢紅綠燈參考（綠燈：企穩 200 天線以上；紅燈：跌穿 200 天線），僅供參考，不鎖倉。
- **買入條件（開倉）**：必須處於「冇持倉」狀態，連續兩日滿 7 分且「高於 50 天線 ≤ {max_diff_50d_pct}%」才會觸發「🆕 今日首次買入」，並以**訊號次日開市價**作為買入價（當日收市先出訊號則顯示「待明日開市」）。
- **持倉管理**：一旦開倉即進入「📦 持倉中」，鎖定開倉日期與買入價並計算已持股日數。未平倉前即使評分回落再重上 7 分，均不會重複觸發新買入。
- **賣出條件（平倉）**：持倉期間若**連續兩日評分低於 6.0** 即觸發「📉 觸發賣出」（見 Tab 4），並以最新收市價作參考賣出價計算升跌幅；平倉後次日起恢復「冇持倉」狀態。
- **股票池與成交額估算**：動態篩選僅從固定 {len(HK_POOL_EXPANDED)} 隻參考名單中挑選近 30 個有效數據日估算成交額最高之 Top {int(top_n)}，並非自動掃描全部港股或實時核對港交所最新港股通合資格名單。成交額以每日「收市價 × 成交股數」估算（先以未四捨五入原始數值排名，顯示時再取至 0.01 億），並非官方逐筆成交金額加總。
- **技術指標計法**：52 周高低位以最近 248 個有效數據日之「收市價」近似計算（非盤中最高／最低價）；200 天線趨勢比較最新值是否高於 22 個有效數據日前之水平。
- **數據來源與日期**：數據來自 Yahoo Finance（已鎖定 `auto_adjust={AUTO_ADJUST}`）。每行已獨立顯示「個股最後數據日期」，「連續 7 分有效日數」按可用有效數據列計算並受 2 年下載長度限制。
        """
    )
