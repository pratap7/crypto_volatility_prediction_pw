import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from data_preprocessing import load_and_preprocess
from feature_engineering import add_features, create_target

df = load_and_preprocess('crypto_data.csv')
df = add_features(df)
df = create_target(df)

# 1. Bitcoin time series
btc = df[df['Symbol'] == 'BTC'].set_index('Date')
fig, ax1 = plt.subplots(figsize=(12,5))
ax1.plot(btc.index, btc['Close'], color='blue', label='Close Price')
ax1.set_ylabel('Price (USD)')
ax2 = ax1.twinx()
ax2.plot(btc.index, btc['vol_20d'], color='red', alpha=0.5, label='20d Volatility')
ax2.set_ylabel('Annualized Volatility')
plt.title('Bitcoin Price and Rolling Volatility')
plt.savefig('btc_volatility.png')

# 2. Correlation heatmap
corr = df[['vol_20d', 'parkinson_20d', 'atr_14d', 'bb_width', 'liq_ratio', 'vol_change', 'spread', 'target_vol']].corr()
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Feature Correlation Matrix')
plt.savefig('correlation_heatmap.png')

# 3. Distribution of target volatility
plt.figure()
df['target_vol'].hist(bins=50, log=True)
plt.xlabel('Future Volatility (annualized)')
plt.ylabel('Frequency (log scale)')
plt.title('Distribution of Target Volatility')
plt.savefig('target_dist.png')

print("EDA plots saved.")