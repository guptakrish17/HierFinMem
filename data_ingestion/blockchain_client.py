import requests
import pandas as pd
from typing import List
from datetime import datetime
import time  # For rate limiting

class BlockchainDataIngest:
    def __init__(self):
        self.base_url = "https://api.blockchain.info/charts"  # Correct API base (.info)
        self.coingecko_url = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart/range"  # Historical market cap

    def fetch_metric(self, metric: str, timespan: str = "all", format_type: str = "json", start: str = None, end: str = None) -> pd.DataFrame:
        """Fetch one metric as DataFrame."""
        params = {'timespan': timespan, 'format': format_type}
        if start:
            params['start'] = int(pd.to_datetime(start).timestamp())
        if end:
            params['end'] = int(pd.to_datetime(end).timestamp())
        response = requests.get(f"{self.base_url}/{metric}", params=params)
        print(f"Fetching {metric}: Status {response.status_code}")  # Debug
        if response.status_code == 200:
            data = response.json()
            if data.get('status') == 'ok' and data.get('values'):
                values = data['values']
                df = pd.DataFrame(values)
                df['timestamp'] = pd.to_datetime(df['x'], unit='s')
                df = df[['timestamp', 'y']].rename(columns={'y': metric.replace('-', '_')})
                return df
            else:
                print(f"API response for {metric}: {data}")  # Debug
                return pd.DataFrame()  # Empty
        else:
            print(f"HTTP Error for {metric}: {response.text}")
            return pd.DataFrame()
        time.sleep(1)  # Rate limit

    def fetch_onchain(self, metrics: List[str] = ['n-unique-addresses', 'output-volume', 'hash-rate', 'trade-volume'], 
                      start: str = "2023-01-01", end: str = "2024-12-01") -> pd.DataFrame:
        """Fetch metrics, align, derive extras."""
        dfs = []
        for metric in metrics:
            df_metric = self.fetch_metric(metric, start=start, end=end)
            if not df_metric.empty:
                dfs.append(df_metric.set_index('timestamp'))
            else:
                print(f"Skipping empty {metric}")

        if not dfs:
            raise ValueError("No metrics fetched—check slugs/dates. Try broader range.")

        # Merge on timestamp (daily)
        combined = pd.concat(dfs, axis=1, join='outer').reset_index()
        combined = combined.dropna(subset=['timestamp'])

        # Historical market cap from CoinGecko
        cg_params = {'vs_currency': 'usd', 'from': int(pd.to_datetime(start).timestamp()), 'to': int(pd.to_datetime(end).timestamp())}
        cg_resp = requests.get(self.coingecko_url, params=cg_params)
        if cg_resp.status_code == 200:
            cg_data = cg_resp.json()['market_caps']
            cg_df = pd.DataFrame(cg_data, columns=['timestamp', 'market_cap'])
            cg_df['timestamp'] = pd.to_datetime(cg_df['timestamp'], unit='ms')
            
            cg_df = cg_df.set_index('timestamp').resample('D').ffill().reset_index()  # .ffill() instead of fillna
            combined = combined.merge(cg_df, on='timestamp', how='left')
        else:
            combined['market_cap'] = 1000000000000  # Fallback ~$1T
            print("Using CoinGecko fallback")

        # Rename to project columns
        if 'n_unique_addresses' in combined.columns:
            combined['active_addresses'] = abs(combined['n_unique_addresses'].diff()).fillna(combined['n_unique_addresses'] * 0.001)  # Abs for positives, small fallback
        if 'output_volume' in combined.columns:
            combined['tx_volume'] = combined['output_volume']
        if 'hash_rate' in combined.columns:
            combined['hash_rate'] = combined['hash_rate']
        if 'trade_volume' in combined.columns:
            combined['exchange_net_flow'] = combined['trade_volume']  # Proxy

        # Derived
        combined['nvt_ratio'] = combined['market_cap'] / combined['tx_volume'].rolling(window=30, min_periods=1).mean()  # 30-day avg for stability
        combined['mvrv_ratio'] = 1.2  # Fallback; see features.py for improvement

        # Whale tx (>100 BTC)
        tx_resp = requests.get("https://blockchain.info/unconfirmed-transactions?format=json")
        if tx_resp.status_code == 200:
            txs = tx_resp.json().get('txs', [])
            large_tx = sum(1 for tx in txs if (tx.get('result', 0) / 1e8) > 100)
            combined['whale_transactions'] = large_tx  # Recent snapshot; historical avg ~3-10
        else:
            combined['whale_transactions'] = 5

        # Select & clean
        final_cols = ['timestamp', 'active_addresses', 'tx_volume', 'exchange_net_flow', 'nvt_ratio', 'mvrv_ratio', 'hash_rate', 'whale_transactions']
        available_cols = [col for col in final_cols if col in combined.columns]
        combined = combined[available_cols].ffill().fillna(0)  # .ffill() here too
        return combined

# Test
if __name__ == "__main__":
    ingest = BlockchainDataIngest()
    df = ingest.fetch_onchain(start="2024-01-01", end="2024-01-10")
    print(df.head())