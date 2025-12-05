# features/sentiment_features.py
import pandas as pd
from transformers import pipeline
import numpy as np

# At the top, replace the pipeline with:
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="./hf_cache/twitter-roberta-sentiment",   # <-- local path
    tokenizer="./hf_cache/twitter-roberta-sentiment",
    device=-1
)

def add_sentiment_features(df: pd.DataFrame, news_df: pd.DataFrame, twitter_sentiment_df: pd.DataFrame, credibility_weights: dict) -> pd.DataFrame:
    """
    Add sentiment scores from news + twitter with source-based credibility weighting
    """
    df = df.copy()

    # Initialize
    df['news_sentiment'] = 0.0
    df['twitter_sentiment'] = 0.0
    df['weighted_sentiment'] = 0.0

    # ---- News Sentiment ----
    if not news_df.empty and len(news_df) > 0:
        news_scores = []
        weights = []

        for _, article in news_df.iterrows():
            # Safely extract source name
            source = article.get('source')
            if isinstance(source, dict):
                source_name = source.get('name', 'unknown').lower()
            elif isinstance(source, str):
                source_name = source.lower()
            else:
                source_name = 'unknown'

            # Get credibility weight
            cred = credibility_weights.get(source_name, 0.3)  # default low trust

            # Get title + description
            text = ""
            if pd.notna(article.get('title')):
                text += str(article['title']) + " "
            if pd.notna(article.get('description')):
                text += str(article['description'])

            if len(text.strip()) > 5:
                try:
                    result = sentiment_pipeline(text[:512])[0]  # truncate long text
                    score = result['score'] if result['label'] in ['POSITIVE', '2', 'LABEL_2'] else -result['score']
                    news_scores.append(score * cred)
                    weights.append(cred)
                except:
                    continue

        if weights:
            df['news_sentiment'] = np.average(news_scores, weights=weights) if sum(weights) > 0 else 0.0
        else:
            df['news_sentiment'] = 0.0
    else:
        df['news_sentiment'] = 0.0

    # ---- Twitter Sentiment (fallback was neutral = 0.0) ----
    if not twitter_sentiment_df.empty and 'score' in twitter_sentiment_df.columns:
        twitter_weight = credibility_weights.get('twitter', 0.5)
        avg_twitter = twitter_sentiment_df['score'].mean()
        df['twitter_sentiment'] = avg_twitter * twitter_weight
    else:
        df['twitter_sentiment'] = 0.0  # neutral

    # ---- Final Weighted Sentiment ----
    df['weighted_sentiment'] = df['news_sentiment'] + df['twitter_sentiment']

    # Optional: sentiment momentum
    df['sentiment_sma7'] = df['weighted_sentiment'].rolling(7).mean()
    df['sentiment_change'] = df['weighted_sentiment'].diff()

    # Fill NaNs
    df[['news_sentiment', 'twitter_sentiment', 'weighted_sentiment', 'sentiment_sma7', 'sentiment_change']] = \
        df[['news_sentiment', 'twitter_sentiment', 'weighted_sentiment', 'sentiment_sma7', 'sentiment_change']].fillna(0)

    return df