import argparse
import numpy as np
from utils.config_parser import load_config
from utils.logger import setup_logger
from data_ingestion.binance_client import BinanceDataIngest
from data_ingestion.blockchain_client import BlockchainDataIngest
from data_ingestion.news_client import NewsDataIngest
from data_ingestion.sentiment_client import SentimentDataIngest
from preprocessing.data_cleaning import clean_dataframe
from preprocessing.scaling import ScalerManager
from features.technical_indicators import add_technical_indicators
from features.onchain_features import add_onchain_features
from features.sentiment_features import add_sentiment_features
from features.interaction_features import add_interaction_features
from training.datamodule import HierFinDataModule
from training.trainer import HierFinMem, setup_trainer
from evaluation.backtest import run_backtest
from evaluation.metrics import compute_ml_metrics
import pandas as pd
import torch
from torch.utils.data import DataLoader
from datetime import datetime, timedelta

logger = setup_logger(__name__, 'hierfinmem.log')

def main(mode: str, config_path: str):
    config = load_config(config_path)
    if mode == 'data':
        # Auto-limit dates for free APIs (last 30 days for price/news, 60 for on-chain to ensure overlap)
        recent_start = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
        onchain_start = (datetime.now() - timedelta(days=60)).strftime('%Y-%m-%d')  # Broader for overlap
        config['data']['start_date'] = recent_start if '2023' in config['data']['start_date'] else config['data']['start_date']
        config['data']['end_date'] = datetime.now().strftime('%Y-%m-%d')

        # Data ingestion and processing
        # CCXT Binance (keys optional for public OHLCV)
        binance = BinanceDataIngest(
            config.get('binance', {}).get('api_key'), 
            config.get('binance', {}).get('api_secret')
        )
        # Fetch price data (convert start_date to ms since for CCXT)
        start_ms = int(pd.to_datetime(config['data']['start_date']).timestamp() * 1000)
        price_df = binance.fetch_ohlcv(
            symbol=config['data']['symbol'].replace('USDT', '/USDT'),  # e.g., BTCUSDT → BTC/USDT
            timeframe=config['data']['interval'],
            since=start_ms  # ms timestamp
        )
        logger.info(f"Fetched {len(price_df)} price rows")

        # On-chain data (free Blockchain.com, broader for overlap)
        blockchain_ingest = BlockchainDataIngest()
        onchain_df = blockchain_ingest.fetch_onchain(
            start=onchain_start,  # 60 days for buffer
            end=config['data']['end_date']
        )
        logger.info(f"Fetched {len(onchain_df)} on-chain rows")

        # Pre-ffill original on-chain (fill any daily gaps)
        onchain_df = onchain_df.sort_values('timestamp')
        onchain_cols = ['active_addresses', 'tx_volume', 'exchange_net_flow', 'nvt_ratio', 'mvrv_ratio', 'hash_rate', 'whale_transactions']
        available_onchain_cols = [col for col in onchain_cols if col in onchain_df.columns]
        onchain_df[available_onchain_cols] = onchain_df[available_onchain_cols].ffill().bfill()
        logger.info(f"Pre-filled on-chain: {len(onchain_df)} rows")

        # Get last known values for fill
        last_known = onchain_df[available_onchain_cols].iloc[-1] if not onchain_df.empty else pd.Series(0, index=available_onchain_cols)

        # Resample on-chain to 1m frequency (deprecation-safe, reindex to price for ffill)
        onchain_df.set_index('timestamp', inplace=True)
        onchain_resampled = onchain_df.resample('1min').ffill()  # '1min' instead of '1T'
        onchain_resampled = onchain_resampled.reindex(price_df['timestamp'])  # Align to price timestamps
        onchain_resampled.reset_index(inplace=True)
        onchain_resampled.rename(columns={'index': 'timestamp'}, inplace=True)
        
        # Post-reindex ffill on on-chain cols + last-known fill for full coverage
        onchain_resampled[available_onchain_cols] = onchain_resampled[available_onchain_cols].ffill().bfill().fillna(last_known)
        logger.info(f"Resampled on-chain to {len(onchain_resampled)} 1m rows (NaNs filled)")

        # News (fallback if no key/package; use recent dates)
        news_data = []
        try:
            news = NewsDataIngest(config['newsapi']['api_key'])
            news_data = news.fetch_news('bitcoin', config['data']['start_date'], config['data']['end_date'])
            logger.info(f"Fetched {len(news_data)} news articles")
        except (ImportError, KeyError, Exception) as e:
            logger.warning(f"News skipped: {e}; using empty")
            news_data = []

        # Sentiment (fallback; snscrape deprecated—use neutral for now. For real: pip install tweepy, add X Dev key to config, update sentiment_client.py with tweepy.Client.search_recent_tweets(query='bitcoin', max_results=100))
        sentiment_df = pd.DataFrame({'score': [0.0] * len(price_df)})  # Neutral fallback
        try:
            sentiment = SentimentDataIngest()
            tweets = sentiment.fetch_tweets('bitcoin', 1000)
            sentiment_df = sentiment.compute_sentiment(tweets)
            logger.info(f"Computed sentiment for {len(tweets)} tweets")
        except (ImportError, Exception) as e:
            logger.warning(f"Sentiment skipped: {e}; using neutral")

        # Merge price and onchain (now aligned & filled)
        df = price_df.merge(onchain_resampled, on='timestamp', how='left')
        logger.info(f"After merge: {len(df)} rows, columns: {df.columns.tolist()[:10]}...")
        # Debug NaNs for on-chain cols
        for col in available_onchain_cols:
            if col in df.columns:
                na_count = df[col].isna().sum()
                logger.info(f"On-chain col {col} NaNs: {na_count}")
        df = df.ffill().bfill()  # Final fill

        # Cleaning
        df = clean_dataframe(df)
        logger.info(f"After cleaning: {len(df)} rows")

        # Scaling (bounded empty for now; RSI added in technical)
        unbounded = ['close', 'volume', 'active_addresses', 'tx_volume', 'hash_rate']
        robust = ['whale_transactions']
        scaler_mgr = ScalerManager()
        scaler_mgr.fit_scalers(df, [], unbounded, robust)
        scaler_mgr.save('scalers.pkl')
        df_scaled = scaler_mgr.transform(df, [], unbounded, robust)

        # Features
        df_features = add_technical_indicators(df_scaled)
        df_features = add_onchain_features(df_features, onchain_resampled)  # Use resampled
        # Sentiment: df, news_df, sentiment_df, credibility_weights
        credibility_weights = {'reuters': 0.95, 'coindesk': 0.80, 'twitter': 0.50}
        news_df = pd.DataFrame(news_data) if news_data else pd.DataFrame()
        df_features = add_sentiment_features(df_features, news_df, sentiment_df, credibility_weights)
        df_features = add_interaction_features(df_features)

        # Add labels
        df_features['return'] = df_features['close'].pct_change(1).shift(-1)
        df_features['action'] = np.where(df_features['return'] > 0.01, 2, 
                                         np.where(df_features['return'] < -0.01, 0, 1))
        df_features['risk'] = df_features['ATR_14'].fillna(0.1)
        df_features.dropna(inplace=True)
        logger.info(f"Final dataset: {len(df_features)} rows, {len(df_features.columns)} cols")

        df_features.to_csv('processed_data.csv', index=False)
        logger.info("Data pipeline complete.")

    elif mode == 'train':
        df = pd.read_csv('processed_data.csv')
        dm = HierFinDataModule(df, config['model']['batch_size'], config['training']['val_split'], config['data']['lookback_days'])
        model = HierFinMem(config)
        trainer = setup_trainer(config)
        trainer.fit(model, dm)
        trainer.save_checkpoint('hierfinmem.ckpt')
        logger.info("Training complete.")

    elif mode == 'evaluate':
        model = HierFinMem.load_from_checkpoint('hierfinmem.ckpt', config=config)
        model.eval()
        df = pd.read_csv('processed_data.csv')
        dm = HierFinDataModule(df, 32, 0, 30)
        dm.setup()
        loader = DataLoader(dm.val_dataset, batch_size=32)

        predictions = []
        y_true_list = []
        with torch.no_grad():
            for batch in loader:
                outputs = model(batch)
                preds = torch.argmax(outputs['action_logits'], dim=1).cpu().numpy()
                predictions.extend(preds)
                y_true_list.extend(batch['action'].cpu().numpy())

        y_true = np.array(y_true_list)
        ml_metrics = compute_ml_metrics(y_true, np.array(predictions))

        pred_df = pd.DataFrame({'action': predictions}, index=df.index[:len(predictions)])
        bt_results = run_backtest(pred_df, df, config['backtest']['initial_capital'],
                                  config['backtest']['fee_rate'], config['backtest']['slippage'])

        logger.info(f"ML Metrics: {ml_metrics}")
        logger.info(f"Backtest: {bt_results}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['data', 'train', 'evaluate'], required=True)
    parser.add_argument('--config', default='configs/config.yaml')
    args = parser.parse_args()
    main(args.mode, args.config)