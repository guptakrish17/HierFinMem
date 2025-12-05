import ccxt
import pandas as pd
from typing import Optional
from datetime import datetime

class BinanceDataIngest:
    def __init__(self, api_key: str = None, api_secret: str = None):
        """CCXT Binance for public historical data—no keys needed."""
        self.exchange = ccxt.binance({
            'apiKey': api_key or '',
            'secret': api_secret or '',
            'enableRateLimit': True,  # Avoid bans
            'options': {'defaultType': 'spot'}
        })

    def fetch_ohlcv(self, symbol: str = 'BTC/USDT', timeframe: str = '1m', 
                    since: Optional[int] = None, limit: int = 1000) -> pd.DataFrame:
        """Fetch OHLCV candles (public, no auth). since=ms timestamp."""
        if since:
            since_ms = int(pd.to_datetime(since).timestamp() * 1000)  # YYYY-MM-DD to ms
        else:
            since_ms = None
        ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, since=since_ms, limit=limit)
        data = []
        for candle in ohlcv:
            data.append({
                'timestamp': pd.to_datetime(candle[0], unit='ms'),
                'open': float(candle[1]),
                'high': float(candle[2]),
                'low': float(candle[3]),
                'close': float(candle[4]),
                'volume': float(candle[5])
            })
        df = pd.DataFrame(data)
        print(f"Fetched {len(df)} candles for {symbol} {timeframe}")  # Debug
        return df.sort_values('timestamp').reset_index(drop=True)

# Test
if __name__ == "__main__":
    ingest = BinanceDataIngest()
    df = ingest.fetch_ohlcv('BTC/USDT', '1m', since='2024-01-01', limit=10)
    print(df.head())