import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from scipy import stats
import pytz
from datetime import datetime, timedelta
import os
import time

# === 引入 TradingView 专用库 ===
try:
    from tvDatafeed import TvDatafeed, Interval
except ImportError:
    st.error("请先安装 TradingView 库: pip install tvdatafeed")
    st.stop()

# ==========================================
# 1. 页面基础配置
# ==========================================
st.set_page_config(
    page_title="QuantAI Pro (TradingView Source)",
    page_icon="🦄",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .metric-card { background-color: #0E1117; border: 1px solid #333; border-radius: 5px; padding: 10px; }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 16px; font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. 核心引擎 (TradingView 数据源)
# ==========================================

# 使用 Streamlit 缓存机制，避免每次刷新都重新登录 TradingView
@st.cache_resource
def init_tv_feed():
    # 匿名模式初始化 (Guest)，不需要账号密码
    # 注意：匿名模式偶尔会有请求限制，但在本地运行通常没问题
    return TvDatafeed()

class ModelEngine:
    def __init__(self, exchange, symbol, proxy):
        self.exchange = exchange # TradingView 需要指定交易所 (如 OANDA, BINANCE)
        self.symbol = symbol
        self.proxy = proxy
        self.ny_tz = pytz.timezone('America/New_York')
        
        # 设置代理
        if self.proxy:
            os.environ["http_proxy"] = self.proxy
            os.environ["https_proxy"] = self.proxy
            
        # 获取全局唯一的 TV 实例
        self.tv = init_tv_feed()

    def get_tv_data(self, timeframe, n_bars=1000):
        """
        从 TradingView 获取历史数据
        """
        # 映射 timeframe 到 tvDatafeed 的 Interval 对象
        interval_map = {
            '1m': Interval.in_1_minute,
            '5m': Interval.in_5_minute,
            '15m': Interval.in_15_minute,
            '30m': Interval.in_30_minute,
            '1h': Interval.in_1_hour,
            '1d': Interval.in_daily
        }
        
        tv_interval = interval_map.get(timeframe, Interval.in_1_minute)
        
        try:
            # 核心抓取函数
            df = self.tv.get_hist(
                symbol=self.symbol,
                exchange=self.exchange,
                interval=tv_interval,
                n_bars=n_bars # 获取最近 1000 根 K 线
            )
            
            if df is None or df.empty:
                return pd.DataFrame()
                
            # TradingView 返回的列名是: symbol, open, high, low, close, volume
            # 我们需要重命名并清洗以匹配原有逻辑
            df.reset_index(inplace=True)
            df.rename(columns={
                'datetime': 'Date',
                'open': 'Open',
                'high': 'High',
                'low': 'Low',
                'close': 'Close',
                'volume': 'Volume'
            }, inplace=True)
            
            df.set_index('Date', inplace=True)
            
            # 时区处理 (TradingView 默认返回通常是 UTC 或 交易所时间)
            # 我们统一转换为 NY 时间
            if df.index.tz is None:
                df.index = df.index.tz_localize('UTC')
            df.index = df.index.tz_convert(self.ny_tz)
            
            return df
            
        except Exception as e:
            st.error(f"TradingView 数据获取失败: {e}")
            return pd.DataFrame()

    def feature_engineering(self, df):
        """特征工程 (保持不变)"""
        df = df.copy()
        
        # 基础特征
        df['Returns'] = df['Close'].pct_change()
        roll_win = 10
        df['Vol'] = df['Returns'].rolling(roll_win).std()
        df['Trend_Fast'] = df['Close'].pct_change(3) 
        df['Trend_Slow'] = df['Close'].pct_change(15)
        
        # 智能单位适配
        last_price = df['Close'].iloc[-1]
        
        # 针对不同价格区间自动调整
        if last_price < 5.0: # 外汇 (AUD)
            multiplier = 10000 
            unit = "Pips"
        elif last_price > 20000: # BTC
            multiplier = 1
            unit = "USD"
        elif last_price > 500: # 黄金 (2600左右)
            multiplier = 10 # 黄金通常精确到0.1美元
            unit = "dL" # decilevel (0.1 USD)
        else:
            multiplier = 100
            unit = "Pts"
            
        df['Target'] = (df['Close'].shift(-1) - df['Close']) * multiplier
        df.dropna(inplace=True)
        return df, multiplier, unit

    def train_predict(self, df):
        """Ridge 回归建模 (保持不变)"""
        features = ['Returns', 'Vol', 'Trend_Fast', 'Trend_Slow']
        X = df[features]
        y = df['Target']
        
        split = int(len(df) * 0.95)
        X_train, y_train = X.iloc[:split], y.iloc[:split]
        X_test, y_test = X.iloc[split:], y.iloc[split:]
        
        model = Ridge(alpha=0.5)
        model.fit(X_train, y_train)
        
        preds = model.predict(X_test)
        sigma = np.std(y_test - preds)
        
        last_row = df.iloc[-1]
        current_X = last_row[features].values.reshape(1, -1)
        pred_val = model.predict(current_X)[0]
        
        return pred_val, sigma

# ==========================================
# 3. 侧边栏
# ==========================================
with st.sidebar:
    st.header("⚙️ 控制台 (TV 源)")
    
    # 资产选择 - 关键修改！
    # TradingView 需要 Exchange:Symbol 格式
    ASSET_MAP = {
        "🇦🇺 AUD/USD (OANDA)": ("OANDA", "AUDUSD"),
        "🟡 Gold/USD (OANDA)": ("OANDA", "XAUUSD"),
        "₿ BTC/USD (Coinbase)": ("COINBASE", "BTCUSD"), # Coinbase 数据很准
        "💷 GBP/USD (OANDA)": ("OANDA", "GBPUSD"),
        "✏️ 自定义": ("CUSTOM", "CUSTOM")
    }
    
    label = st.selectbox("标的选择:", list(ASSET_MAP.keys()))
    
    if label == "✏️ 自定义":
        col_ex, col_sym = st.columns(2)
        exchange = col_ex.text_input("交易所 (如 BINANCE)", "BINANCE")
        symbol = col_sym.text_input("代码 (如 ETHUSDT)", "ETHUSDT")
    else:
        exchange, symbol = ASSET_MAP[label]

    proxy = st.text_input("代理 (HTTP):", value="http://127.0.0.1:33210")
    if st.button("🔴 强制刷新"): st.rerun()

# ==========================================
# 4. 主界面
# ==========================================
st.title(f"🦄 {symbol} 实时量化模型")
st.caption(f"Source: TradingView ({exchange}) | Mode: Ridge Regression AI")

engine = ModelEngine(exchange, symbol, proxy)

tabs = st.tabs(["1 Min", "5 Min", "15 Min", "30 Min", "1 Hour", "1 Day"])
intervals = ['1m', '5m', '15m', '30m', '1h', '1d']

def render_tab(interval):
    with st.spinner(f'Fetching {interval} data from TradingView...'):
        # 1. 获取数据 (一次性获取 1000 根 K 线，足够建模)
        df = engine.get_tv_data(interval, n_bars=1000)
        
        if df.empty:
            st.warning(f"⚠️ 无法从 TradingView 获取 {symbol} 数据。\n请检查交易所代码是否正确，或尝试更换代理。")
            return

        # 2. 建模与预测
        current_price = df['Close'].iloc[-1]
        df_clean, multiplier, unit = engine.feature_engineering(df)
        pred_val, sigma = engine.train_predict(df_clean)
        
        # 3. 计算目标
        price_change = pred_val / multiplier
        target_price = current_price + price_change
        
        # 4. 概率
        dist = stats.norm(loc=pred_val, scale=sigma)
        prob_up = dist.sf(0) * 100
        
        # 5. UI 指标
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("当前价格 (TV)", f"{current_price:,.5f}")
        c2.metric(f"未来 {interval} 预测", f"{pred_val:+.2f} {unit}", 
                  delta_color="off" if pred_val > 0 else "inverse")
        c3.metric("预测目标位", f"{target_price:,.5f}")
        c4.metric("看涨概率", f"{prob_up:.1f}%", delta=f"{prob_up-50:.1f}%")
        
        # 建议
        direction = "🟢 做多 (LONG)" if pred_val > 0 else "🔴 做空 (SHORT)"
        st.markdown(f"#### AI 建议: {direction}")
        
        # 6. 图表 (Plotly)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_width=[0.2, 0.8], vertical_spacing=0.03)
        
        # 只显示最近 100 根
        recent_df = df.iloc[-100:]
        
        fig.add_trace(go.Candlestick(x=recent_df.index,
                                     open=recent_df['Open'], high=recent_df['High'],
                                     low=recent_df['Low'], close=recent_df['Close'],
                                     name='Price'), row=1, col=1)
        
        # 预测虚线
        last_time = recent_df.index[-1]
        delta_map = {
            '1m': timedelta(minutes=1), '5m': timedelta(minutes=5),
            '15m': timedelta(minutes=15), '30m': timedelta(minutes=30),
            '1h': timedelta(hours=1), '1d': timedelta(days=1)
        }
        future_time = last_time + delta_map[interval]
        
        fig.add_trace(go.Scatter(
            x=[last_time, future_time],
            y=[current_price, target_price],
            mode='lines+markers',
            line=dict(color='yellow', width=2, dash='dot'),
            name='Forecast'
        ), row=1, col=1)
        
        fig.add_trace(go.Bar(x=recent_df.index, y=recent_df['Volume'], marker_color='#333'), row=2, col=1)
        
        fig.update_layout(height=550, xaxis_rangeslider_visible=False, template="plotly_dark",
                          margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)
        
        # 7. 概率与风控
        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown(f"**📊 {interval} 波动概率**")
            # 自动调整显示档位
            if unit == "Pips": levels = [5, 10, 20]
            elif unit == "USD" and current_price > 1000: levels = [50, 100, 300]
            elif unit == "dL": levels = [2, 5, 10] # 黄金 0.2, 0.5, 1.0 美元
            else: levels = [10, 20, 50]
            
            p_data = []
            for l in levels:
                p_u = dist.sf(l) * 100
                p_d = dist.cdf(-l) * 100
                p_data.append([f"> {l} {unit}", f"{p_u:.1f}%", f"{p_d:.1f}%"])
            st.table(pd.DataFrame(p_data, columns=['幅度', '上涨 %', '下跌 %']))
            
        with cc2:
            st.markdown("**🛡️ 建议风控位**")
            sl_val = sigma * 1.0 / multiplier
            tp_val = sigma * 1.5 / multiplier
            
            if pred_val > 0:
                sl = current_price - sl_val
                tp = current_price + tp_val
            else:
                sl = current_price + sl_val
                tp = current_price - tp_val
                
            st.info(f"止损 (SL): {sl:,.5f}")
            st.success(f"止盈 (TP): {tp:,.5f}")

for i, tab in enumerate(tabs):
    with tab:
        render_tab(intervals[i])