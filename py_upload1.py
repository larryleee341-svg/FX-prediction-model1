import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from scipy import stats
import pytz
from datetime import datetime, timedelta
import os

# ==========================================
# 1. 页面基础配置
# ==========================================
st.set_page_config(
    page_title="QuantAI Cloud",
    page_icon="⚡",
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
# 2. 核心数据引擎 (云端优化版)
# ==========================================
class DataEngine:
    def __init__(self, symbol):
        self.symbol = symbol
        self.ny_tz = pytz.timezone('America/New_York')
        # 云端部署不需要设置代理，直接直连

    def get_realtime_price(self):
        """
        【强制实时】获取最近 1 分钟数据，确保价格与 TradingView 同步
        """
        try:
            # 强制下载最近1天内的1分钟级数据
            df = yf.download(self.symbol, period="1d", interval="1m", progress=False)
            if df.empty: return None
            
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            
            # 返回最后一根K线的收盘价
            return df['Close'].iloc[-1]
        except:
            return None

    def get_modeling_data(self, timeframe):
        """获取建模历史数据"""
        period_map = {
            '1m': '5d',   '5m': '55d', 
            '15m': '55d', '30m': '55d',
            '1h': '730d', '1d': '5y'
        }
        period = period_map.get(timeframe, '1y')
        
        try:
            df = yf.download(self.symbol, period=period, interval=timeframe, progress=False)
            if df.empty: return pd.DataFrame()

            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.columns = [c.capitalize() for c in df.columns]
            
            # 自动修复数据断档 (修复 BTC K线不连续问题)
            df.fillna(method='ffill', inplace=True)
            df.fillna(method='bfill', inplace=True)
            
            if df.index.tz is None:
                df.index = df.index.tz_localize('UTC')
            df.index = df.index.tz_convert(self.ny_tz)
            
            return df
        except Exception:
            return pd.DataFrame()

    def run_ai_model(self, df):
        """Ridge 回归模型计算"""
        df = df.copy()
        df['Returns'] = df['Close'].pct_change()
        df['Vol'] = df['Returns'].rolling(10).std()
        df['Trend'] = df['Close'].pct_change(5)
        
        last_price = df['Close'].iloc[-1]
        # 智能适配单位
        if last_price < 2.0: multiplier = 10000; unit = "Pips"
        elif last_price > 500: multiplier = 1; unit = "USD"
        else: multiplier = 100; unit = "Pts"
            
        df['Target'] = (df['Close'].shift(-1) - df['Close']) * multiplier
        df.dropna(inplace=True)
        
        features = ['Returns', 'Vol', 'Trend']
        X = df[features]; y = df['Target']
        
        # 训练
        split = int(len(df) * 0.95)
        model = Ridge(alpha=0.5)
        model.fit(X.iloc[:split], y.iloc[:split])
        
        # 预测
        preds = model.predict(X.iloc[split:])
        sigma = np.std(y.iloc[split:] - preds)
        
        last_row = df.iloc[-1]
        pred_val = model.predict(last_row[features].values.reshape(1, -1))[0]
        
        return pred_val, sigma, multiplier, unit

# ==========================================
# 3. 侧边栏
# ==========================================
with st.sidebar:
    st.header("⚙️ 交易控制台")
    
    ASSET_MAP = {
        "🇦🇺 AUD/USD (澳美)": "AUDUSD=X",
        "🟡 XAU/USD (黄金)": "XAUUSD=X", 
        "₿ BTC/USD (比特币)": "BTC-USD",
        "💷 GBP/USD (镑美)": "GBPUSD=X",
        "✏️ 自定义": "CUSTOM"
    }
    label = st.selectbox("标的:", list(ASSET_MAP.keys()))
    
    if label == "✏️ 自定义":
        symbol = st.text_input("Yahoo代码:", "ETH-USD")
    else:
        symbol = ASSET_MAP[label]

    st.caption("Status: Cloud Connected 🟢")
    if st.button("🔴 刷新数据"): st.rerun()

# ==========================================
# 4. 主界面
# ==========================================
st.title(f"⚡ {label.split('(')[0]} 实时量化模型")

engine = DataEngine(symbol)

tabs = st.tabs(["1 Min", "5 Min", "15 Min", "30 Min", "1 Hour", "1 Day"])
intervals = ['1m', '5m', '15m', '30m', '1h', '1d']

def render_tab(interval):
    with st.spinner(f'正在分析 {interval} 数据...'):
        # 1. 获取建模数据
        df_hist = engine.get_modeling_data(interval)
        if df_hist.empty:
            st.warning(f"无法获取 {interval} 数据。可能原因: 周末休市或网络波动。")
            return

        # 2. 获取实时报价 (双轨制)
        real_price = engine.get_realtime_price()
        current_price = real_price if real_price else df_hist['Close'].iloc[-1]

        # 3. 运行模型
        pred_val, sigma, multiplier, unit = engine.run_ai_model(df_hist)
        target_price = current_price + (pred_val / multiplier)
        
        # 4. 概率计算
        dist = stats.norm(loc=pred_val, scale=sigma)
        prob_up = dist.sf(0) * 100
        
        # 5. UI 展示
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🔥 实时价格", f"{current_price:,.5f}")
        c2.metric(f"未来 {interval} 预测", f"{pred_val:+.2f} {unit}", 
                  delta_color="off" if pred_val > 0 else "inverse")
        c3.metric("预测目标位", f"{target_price:,.5f}")
        c4.metric("看涨概率", f"{prob_up:.1f}%", delta=f"{prob_up-50:.1f}%")
        
        direction = "🟢 LONG (做多)" if pred_val > 0 else "🔴 SHORT (做空)"
        st.markdown(f"#### AI 建议: {direction}")
        
        # 6. 图表
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_width=[0.2, 0.8], vertical_spacing=0.03)
        recent = df_hist.iloc[-100:]
        
        fig.add_trace(go.Candlestick(x=recent.index, open=recent['Open'], high=recent['High'],
                                     low=recent['Low'], close=recent['Close'], name='Price'), row=1, col=1)
        
        # 预测线
        last_time = recent.index[-1]
        delta_map = {'1m':1, '5m':5, '15m':15, '30m':30, '1h':60, '1d':1440}
        future_time = last_time + timedelta(minutes=delta_map.get(interval, 60))
        
        fig.add_trace(go.Scatter(x=[last_time, future_time], y=[current_price, target_price],
                                 mode='lines+markers', line=dict(color='yellow', width=2, dash='dot'),
                                 name='Forecast'), row=1, col=1)
        
        fig.add_trace(go.Bar(x=recent.index, y=recent['Volume'], marker_color='#333'), row=2, col=1)
        fig.update_layout(height=500, xaxis_rangeslider_visible=False, template="plotly_dark", margin=dict(t=10,b=0,l=0,r=0))
        st.plotly_chart(fig, use_container_width=True)
        
        # 7. 风控表
        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown(f"**📊 {interval} 波动概率**")
            if unit == "Pips": levels = [5, 10, 20]
            elif unit == "USD" and current_price > 1000: levels = [100, 300, 500]
            elif unit == "USD": levels = [2, 5, 10]
            else: levels = [10, 20, 50]
            
            p_data = [[f"> {l} {unit}", f"{dist.sf(l)*100:.1f}%", f"{dist.cdf(-l)*100:.1f}%"] for l in levels]
            st.table(pd.DataFrame(p_data, columns=['幅度', '上涨%', '下跌%']))
            
        with cc2:
            st.markdown("**🛡️ 风控建议**")
            sl_val = sigma * 1.0 / multiplier
            tp_val = sigma * 1.5 / multiplier
            if pred_val > 0:
                sl = current_price - sl_val; tp = current_price + tp_val
            else:
                sl = current_price + sl_val; tp = current_price - tp_val
            st.info(f"止损 (SL): {sl:,.5f}")
            st.success(f"止盈 (TP): {tp:,.5f}")

for i, tab in enumerate(tabs):
    with tab:
        render_tab(intervals[i])