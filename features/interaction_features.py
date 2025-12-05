import pandas as pd
import numpy as np

def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interaction features."""
    df = df.copy()

    # RSI * Volatility
    if 'RSI_14' in df and 'ATR_14' in df:
        df['RSI_vol_interact'] = df['RSI_14'] * (df['ATR_14'] / df['close'])

    # Momentum * Volume
    if 'ROC_14' in df and 'volume' in df:
        df['momentum_volume'] = df['ROC_14'] * np.log(df['volume'] + 1)

    # Price / SMA
    if 'close' in df and 'SMA_30' in df:
        df['price_sma_ratio'] = df['close'] / df['SMA_30']

    # Sentiment * Exchange Flow
    if 'sentiment_combined' in df and 'exchange_flow_net' in df:
        df['sentiment_flow'] = df['sentiment_combined'] * (df['exchange_flow_net'] / df['volume'])

    # Whale Count * Price Change
    if 'whale_transactions' in df and 'close' in df:
        df['whale_price_corr'] = df['whale_transactions'].rolling(7).corr(df['close'].pct_change())

    df = df.fillna(0)
    return df