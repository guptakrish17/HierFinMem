import pandas as pd
import numpy as np
import talib  # TA-Lib for indicators
from utils.logger import setup_logger
logger = setup_logger(__name__)

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators using TA-Lib (matches PDF blueprint)."""
    df = df.copy()

    # Trend: SMA, EMA (windows 7/14/30/60/200)
    for window in [7, 14, 30, 60, 200]:
        df[f'SMA_{window}'] = talib.SMA(df['close'].values, timeperiod=window)
        if window != 200:  # EMA for shorter
            df[f'EMA_{window}'] = talib.EMA(df['close'].values, timeperiod=window)

    # Momentum: RSI (14/28), MACD, ROC (7/14/30)
    df['RSI_14'] = talib.RSI(df['close'].values, timeperiod=14)
    df['RSI_28'] = talib.RSI(df['close'].values, timeperiod=28)
    macd_line, signal_line, hist = talib.MACD(df['close'].values, fastperiod=12, slowperiod=26, signalperiod=9)
    df['MACD'] = macd_line
    df['MACD_signal'] = signal_line
    for period in [7, 14, 30]:
        df[f'ROC_{period}'] = talib.ROC(df['close'].values, timeperiod=period)

    # Volatility: Bollinger Bands, ATR (14)
    upper, middle, lower = talib.BBANDS(df['close'].values, timeperiod=20, nbdevup=2, nbdevdn=2)
    df['BB_high'] = upper
    df['BB_low'] = lower
    df['BB_width'] = (upper - lower) / df['close']
    df['ATR_14'] = talib.ATR(df['high'].values, df['low'].values, df['close'].values, timeperiod=14)

    # Fill NaNs (forward/backward, then 0)
    df = df.ffill().bfill().fillna(0)

    logger.info(f"Added {len([col for col in df.columns if col.startswith(('SMA_', 'EMA_', 'RSI_', 'MACD', 'ROC_', 'BB_', 'ATR_'))])} technical indicators")
    return df