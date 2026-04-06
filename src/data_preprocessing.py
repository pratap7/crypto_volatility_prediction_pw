import pandas as pd
import numpy as np

def load_and_preprocess(file_path):
    df = pd.read_csv(file_path, parse_dates=['Date'])
    # Sort and handle duplicates
    df = df.sort_values(['Symbol', 'Date']).drop_duplicates(['Symbol', 'Date'])
    # Basic price sanity
    df = df[(df['High'] >= df['Low']) & (df['High'] >= df['Close']) & (df['Low'] <= df['Close'])]
    # Forward fill small gaps (max 2 days)
    cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'MarketCap']
    df[cols] = df.groupby('Symbol')[cols].transform(lambda x: x.ffill(limit=2))
    df.dropna(inplace=True)
    return df   