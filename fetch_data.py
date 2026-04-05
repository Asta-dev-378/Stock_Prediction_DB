import requests
import pandas as pd
import streamlit as st

API_KEY = "U9C1TS4NIVAAYUSX"

@st.cache_data(ttl=3600)  # Cache data for 1 hour to avoid hitting API limits
def fetch_stock_data(symbol):
    # Using 'compact' outputsize because 'full' is a premium Alpha Vantage feature now. This returns the latest 100 data points.
    url = f"https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol={symbol}&outputsize=compact&apikey={API_KEY}"
    response = requests.get(url)
    
    if response.status_code != 200:
        raise ValueError("Failed to fetch data from API. Please verify your connection.")

    data = response.json()

    if "Time Series (Daily)" not in data:
        if "Note" in data: # Usually means rate limit
            raise ValueError(f"API Rate Limit Exceeded: {data['Note']}")
        if "Information" in data:
            raise ValueError(f"API Information: {data['Information']}")
        if "Error Message" in data:
            raise ValueError(f"Invalid Symbol '{symbol}' or API Error.")
        raise ValueError("Invalid Response from Alpha Vantage API")

    df = pd.DataFrame(data["Time Series (Daily)"]).T
    df = df.astype(float)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    # Rename columns to standard names
    df.rename(columns={
        "1. open": "Open",
        "2. high": "High",
        "3. low": "Low",
        "4. close": "Close",
        "5. volume": "Volume"
    }, inplace=True)
    
    # We might not need all history, let's limit to last 5 years to save memory
    df = df[df.index >= (pd.Timestamp.now() - pd.DateOffset(years=5))]
    return df