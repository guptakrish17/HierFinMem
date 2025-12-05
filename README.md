# HierFinMem: Hierarchical Multi-Agent Memory Model for Cryptocurrency Trading

## Overview
This is a complete, modular implementation of HierFinMem, a state-of-the-art interpretable deep learning architecture for automated cryptocurrency trading. It follows the 9-layer architecture described in the research reports, using PyTorch Lightning for training.

## Project Structure
- **data_ingestion/**: Fetches raw data from APIs (Binance for OHLCV, Glassnode for on-chain, NewsAPI for news, snscrape for sentiment).
- **preprocessing/**: Cleans and normalizes data.
- **features/**: Computes 63+ engineered features (technical indicators, on-chain metrics, sentiment scores, interactions).
- **agents/**: Specialist PyTorch LightningModules (OnChainAgent, OffChainAgent, TechnicalAgent).
- **models/**: Hybrid temporal processor (multi-scale CNN + Transformer).
- **fusion/**: Cross-agent attention-based fusion.
- **decision/**: Action classifier and risk assessor.
- **training/**: DataModule, Trainer setup, reflective learning loop.
- **evaluation/**: Backtesting and performance metrics (Sharpe, drawdown, etc.).
- **utils/**: Utilities for config, logging, memory buffer, similarity search.
- **configs/**: YAML config for hyperparameters and API keys.

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Set API keys in `configs/config.yaml` (Binance, Glassnode, NewsAPI).
3. Run data pipeline: `python main.py --mode data`
4. Train: `python main.py --mode train`
5. Evaluate: `python main.py --mode evaluate`

## Key Features
- Handles heterogeneous data (price, on-chain, news, sentiment).
- Adaptive reflective learning for regime changes.
- Full explainability: Trace decisions to agents and inputs.
- Backtesting with realistic fees/slippage.

For full details, see attached research reports.