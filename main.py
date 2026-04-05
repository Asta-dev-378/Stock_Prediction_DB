import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import datetime

from fetch_data import fetch_stock_data
from lstm_model import preprocess_data, build_model

st.set_page_config(page_title="Stock Analysis & Prediction", page_icon="📈", layout="wide")

# Custom CSS for a professional look
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fc;
    }
    h1, h2, h3 {
        color: #1f2937;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        text-align: center;
    }
    .stProgress .st-bo {
        background-color: #3b82f6;
    }
    </style>
""", unsafe_allow_html=True)

# Helper functions for Tech Analysis
def compute_sma(data, window):
    return data.rolling(window=window).mean()

def compute_ema(data, window):
    return data.ewm(span=window, adjust=False).mean()

def compute_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean() # Simplified RSI
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def compute_macd(data, slow=26, fast=12, signal=9):
    exp1 = data.ewm(span=fast, adjust=False).mean()
    exp2 = data.ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    sig = macd.ewm(span=signal, adjust=False).mean()
    return macd, sig

# --- Sidebar ---
st.sidebar.title("Configuration ⚙️")
st.sidebar.markdown("Configure your analysis and prediction parameters below.")

# Stock Selection
st.sidebar.subheader("Stock Selection")
ticker_input = st.sidebar.text_input("Enter Ticker Symbol (e.g., AAPL, TSLA, MSFT)", "AAPL").upper().strip()

# Date Range Filter
st.sidebar.subheader("Data Options")
years_back = st.sidebar.slider("Years of Historical Data", min_value=1, max_value=5, value=2)

# Model Hyperparameters
st.sidebar.subheader("MLP Parameters")
look_back = st.sidebar.slider("Look-back window (days)", min_value=10, max_value=50, value=30, step=5)
epochs = st.sidebar.slider("Training Epochs", min_value=5, max_value=50, value=10, step=5)

st.title(f"📈 Stock Analysis & Prediction: {ticker_input}")

try:
    with st.spinner(f"Fetching data for {ticker_input}..."):
        df = fetch_stock_data(ticker_input)
        
    # Filter by user selected years
    cutoff_date = pd.Timestamp.now() - pd.DateOffset(years=years_back)
    df = df[df.index >= cutoff_date]
    
    if df.empty:
        st.error(f"No data available for {ticker_input} within the selected timeframe.")
        st.stop()

    current_price = df['Close'].iloc[-1]
    prev_price = df['Close'].iloc[-2]
    price_change = current_price - prev_price
    pct_change = (price_change / prev_price) * 100

    # Display Top Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Latest Close", f"${current_price:.2f}", f"{price_change:.2f} ({pct_change:.2f}%)")
    with col2:
        st.metric("52-Week High", f"${df['High'].tail(252).max():.2f}")
    with col3:
        st.metric("52-Week Low", f"${df['Low'].tail(252).min():.2f}")
    with col4:
        avg_vol = df['Volume'].tail(20).mean() / 1e6
        st.metric("Avg Volume (20d)", f"{avg_vol:.2f}M")

    # Tabs
    tab1, tab2, tab3 = st.tabs(["📊 Market Overview", "🔬 Technical Analysis", "🤖 AI Prediction"])
    
    with tab1:
        st.subheader(f"Historical Chart ({years_back} Years)")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                            vertical_spacing=0.03, subplot_titles=(f'{ticker_input} Price', 'Volume'), 
                            row_width=[0.2, 0.7])

        # Candlestick
        fig.add_trace(go.Candlestick(x=df.index,
                                     open=df['Open'], high=df['High'],
                                     low=df['Low'], close=df['Close'],
                                     name='Price'), row=1, col=1)
        
        # Volume
        colors = ['red' if row['Open'] - row['Close'] >= 0 
                  else 'green' for index, row in df.iterrows()]
        fig.add_trace(go.Bar(x=df.index, y=df['Volume'],
                             marker_color=colors, name='Volume'), row=2, col=1)

        fig.update_layout(height=600, xaxis_rangeslider_visible=False, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Show Raw Data"):
            st.dataframe(df.tail(100).sort_index(ascending=False))

    with tab2:
        st.subheader("Technical Indicators")
        
        df_ta = df.copy()
        df_ta['SMA_20'] = compute_sma(df_ta['Close'], 20)
        df_ta['SMA_50'] = compute_sma(df_ta['Close'], 50)
        df_ta['EMA_20'] = compute_ema(df_ta['Close'], 20)
        df_ta['RSI'] = compute_rsi(df_ta['Close'], 14)
        macd, macd_signal = compute_macd(df_ta['Close'])
        df_ta['MACD'] = macd
        df_ta['MACD_Signal'] = macd_signal
        
        # Plot TA options
        ta_option = st.selectbox("Select Indicator to View", ["Moving Averages", "RSI", "MACD"])
        
        if ta_option == "Moving Averages":
            fig_ma = go.Figure()
            fig_ma.add_trace(go.Scatter(x=df_ta.index, y=df_ta['Close'], mode='lines', name='Close', line=dict(color='black', width=1)))
            fig_ma.add_trace(go.Scatter(x=df_ta.index, y=df_ta['SMA_20'], mode='lines', name='SMA 20', line=dict(color='blue')))
            fig_ma.add_trace(go.Scatter(x=df_ta.index, y=df_ta['SMA_50'], mode='lines', name='SMA 50', line=dict(color='red')))
            fig_ma.add_trace(go.Scatter(x=df_ta.index, y=df_ta['EMA_20'], mode='lines', name='EMA 20', line=dict(color='green', dash='dot')))
            fig_ma.update_layout(title="Price with Moving Averages", template="plotly_white", height=500)
            st.plotly_chart(fig_ma, use_container_width=True)
            
        elif ta_option == "RSI":
            fig_rsi = go.Figure()
            fig_rsi.add_trace(go.Scatter(x=df_ta.index, y=df_ta['RSI'], mode='lines', name='RSI', line=dict(color='purple')))
            fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
            fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
            fig_rsi.update_layout(title="Relative Strength Index (14 Days)", template="plotly_white", height=400, yaxis=dict(range=[0, 100]))
            st.plotly_chart(fig_rsi, use_container_width=True)
            
        elif ta_option == "MACD":
            fig_macd = go.Figure()
            fig_macd.add_trace(go.Scatter(x=df_ta.index, y=df_ta['MACD'], mode='lines', name='MACD', line=dict(color='blue')))
            fig_macd.add_trace(go.Scatter(x=df_ta.index, y=df_ta['MACD_Signal'], mode='lines', name='Signal', line=dict(color='red')))
            fig_macd.add_bar(x=df_ta.index, y=df_ta['MACD'] - df_ta['MACD_Signal'], name='Histogram', marker_color='gray')
            fig_macd.update_layout(title="MACD (12, 26, 9)", template="plotly_white", height=400)
            st.plotly_chart(fig_macd, use_container_width=True)


    with tab3:
        st.subheader("Deep Learning Forecast (LSTM)")
        st.markdown(f"Train an AI model to predict the next closing price based on the last **{look_back}** days.")
        
        if st.button("🚀 Train Model & Predict"):
            
            close_data = df['Close'].values
            
            if len(close_data) < look_back + 10:
                st.error("Not enough data to train. Please increase historical data timeframe or decrease look-back window.")
            else:
                st.info("Initiating model training... This might take a minute.")
                
                # Preprocess Data
                progress_text = "Preparing Data..."
                my_bar = st.progress(0, text=progress_text)
                
                X, y, scaler = preprocess_data(close_data, look_back)
                
                # Split roughly 80/20 for testing (though in this basic app we just train on all to predict next)
                train_size = int(len(X) * 0.8)
                X_train, y_train = X, y # Training on full dataset to maximize recent data value
                
                my_bar.progress(20, text="Building MLP Architecture...")
                model = build_model(epochs=epochs)
                
                my_bar.progress(40, text=f"Training model for {epochs} iterations...")
                
                # Train the model
                model.fit(X_train, y_train)
                
                my_bar.progress(80, text="Generating Predictions...")
                
                # Predict next day
                last_days = close_data[-look_back:]
                last_days_scaled = scaler.transform(last_days.reshape(-1, 1))
                X_test = np.array([last_days_scaled.flatten()])
                
                predicted_price_scaled = model.predict(X_test)
                # Reshape back for inverse transform
                predicted_price = scaler.inverse_transform(predicted_price_scaled.reshape(-1, 1))[0][0]
                
                # Calculate RMSE on the whole set to show some evaluation metric
                predictions = model.predict(X)
                predictions = scaler.inverse_transform(predictions.reshape(-1, 1))
                y_true = scaler.inverse_transform(y.reshape(-1, 1))
                rmse = np.sqrt(np.mean(((predictions - y_true) ** 2)))
                
                my_bar.progress(100, text="Done!")
                st.success("Training Complete!")
                
                # Results Display
                st.markdown("### Prediction Results")
                
                pred_col1, pred_col2 = st.columns(2)
                with pred_col1:
                    st.metric("Predicted Next Day Close", f"${predicted_price:.2f}", 
                              f"{predicted_price - current_price:.2f}")
                with pred_col2:
                    st.metric("Training RMSE", f"${rmse:.2f}")
                    
                # Plot Actual vs Predicted for the entire history
                st.subheader("Model Fit (Historical vs Predicted)")
                
                # Create dates array for predictions (starts from look_back index)
                pred_dates = df.index[look_back:]
                
                fig_predict = go.Figure()
                fig_predict.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines', name='Actual Price'))
                fig_predict.add_trace(go.Scatter(x=pred_dates, y=predictions.flatten(), mode='lines', name='Model Fit', line=dict(color='orange')))
                
                # Add the next day predicted point
                next_day = df.index[-1] + pd.Timedelta(days=1)
                # If it falls on weekend we should technically skip, but for simplicity:
                if next_day.weekday() >= 5: 
                    next_day += pd.Timedelta(days=7 - next_day.weekday())
                    
                fig_predict.add_trace(go.Scatter(x=[next_day], y=[predicted_price], mode='markers', name='Next Day Prediction', marker=dict(color='red', size=10, symbol='star')))
                
                fig_predict.update_layout(template="plotly_white", height=500)
                st.plotly_chart(fig_predict, use_container_width=True)
                
                st.caption("Note: LSTMs are sensitive to hyperparameters and random initialization. Stock prices are highly volatile and unpredictable. This tool is for educational purposes only.")

except Exception as e:
    st.error(f"An error occurred: {str(e)}")