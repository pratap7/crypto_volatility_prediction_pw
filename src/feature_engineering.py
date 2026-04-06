import pandas as pd
import numpy as np

def add_features(df):
    # Daily log return
    df['return'] = df.groupby('Symbol')['Close'].transform(lambda x: np.log(x / x.shift(1)))
    
    # Historical volatility (20d, annualized)
    df['vol_20d'] = df.groupby('Symbol')['return'].transform(lambda x: x.rolling(20).std() * np.sqrt(252))
    
    # Parkinson volatility (annualized)
    df['parkinson'] = (1/(4*np.log(2))) * (np.log(df['High']/df['Low']))**2
    df['parkinson_20d'] = df.groupby('Symbol')['parkinson'].transform(lambda x: np.sqrt(x.rolling(20).mean() * 252))
    
    # Average True Range (ATR)
    prev_close = df.groupby('Symbol')['Close'].shift(1)
    tr = pd.concat([df['High']-df['Low'], 
                    (df['High']-prev_close).abs(), 
                    (df['Low']-prev_close).abs()], axis=1).max(axis=1)
    df['atr_14d'] = tr.groupby(df['Symbol']).transform(lambda x: x.rolling(14).mean())
    
    # Bollinger Band width
    rolling_mean = df.groupby('Symbol')['Close'].transform(lambda x: x.rolling(20).mean())
    rolling_std = df.groupby('Symbol')['Close'].transform(lambda x: x.rolling(20).std())
    df['bb_width'] = (2 * rolling_std) / rolling_mean
    
    # Liquidity ratio
    df['liq_ratio'] = df['Volume'] / df['MarketCap']
    
    # Volume change
    df['vol_change'] = df.groupby('Symbol')['Volume'].pct_change()
    
    # OHLC spread
    df['spread'] = (df['High'] - df['Low']) / df['Close']
    
    return df

def create_target(df, forward_days=5):
    # Forward realized volatility (annualized)
    future_returns = df.groupby('Symbol')['return'].shift(-forward_days).rolling(forward_days).std()
    df['target_vol'] = future_returns.groupby(df['Symbol']).transform(lambda x: x * np.sqrt(252))
    return df.dropna(subset=['target_vol'])