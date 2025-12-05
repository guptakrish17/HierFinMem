import pandas as pd
import numpy as np

def add_onchain_features(df: pd.DataFrame, onchain_df: pd.DataFrame) -> pd.DataFrame:
    """Merge and add on-chain features, with checks for missing columns."""
    df = df.merge(onchain_df, on='timestamp', how='left')

    # Ratios (check cols exist)
    if 'market_cap' in df and 'tx_volume' in df and df['tx_volume'].sum() > 0:
        df['NVT_ratio'] = df['market_cap'] / df['tx_volume']
    else:
        df['NVT_ratio'] = 0.0  # Fallback

    if 'market_value' in df and 'realized_value' in df and df['realized_value'].sum() > 0:
        df['MVRV_ratio'] = df['market_value'] / df['realized_value']
    else:
        df['MVRV_ratio'] = 1.2  # Fallback

    # Flows normalized (check cols)
    if 'exchange_outflow' in df and 'exchange_inflow' in df:
        df['exchange_flow_net'] = df['exchange_outflow'] - df['exchange_inflow']
    else:
        df['exchange_flow_net'] = 0.0

    if 'volume' in df and df['volume'].sum() > 0:
        df['flow_volume_ratio'] = df['exchange_flow_net'] / df['volume']
    else:
        df['flow_volume_ratio'] = 0.0

    # Improved MVRV (simple realized value approx: market_cap * 0.8)
    if 'market_cap' in df:
        df['realized_value'] = df['market_cap'] * 0.8  # Approx 80% realized
        df['mvrv_ratio'] = df['market_cap'] / df['realized_value']
    else:
        df['mvrv_ratio'] = 1.2

    # SMAs for on-chain (check cols)
    for col in ['active_addresses', 'tx_volume', 'hash_rate']:
        if col in df:
            df[f'{col}_sma7'] = df[col].rolling(7).mean()
            df[f'{col}_sma30'] = df[col].rolling(30).mean()

    # Whale transactions (check and fallback)
    if 'whale_transactions' in df:
        df['whale_transactions_sma'] = df['whale_transactions'].rolling(window=7).mean()  # 7-day avg
    else:
        df['whale_transactions_sma'] = 5.0  # Avg daily fallback

    df = df.ffill().bfill().fillna(0)  # Deprecation-safe fill
    return df