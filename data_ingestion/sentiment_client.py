import snscrape.modules.twitter as sntwitter
import pandas as pd
from transformers import pipeline
from typing import List

class SentimentDataIngest:
    def __init__(self):
        self.sentiment_pipeline = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")

    def fetch_tweets(self, query: str, limit: int = 100) -> List[str]:
        """Fetch tweets using snscrape."""
        tweets = []
        for i, tweet in enumerate(sntwitter.TwitterSearchScraper(query).get_items()):
            if i >= limit:
                break
            tweets.append(tweet.content)
        return tweets

    def compute_sentiment(self, texts: List[str]) -> pd.DataFrame:
        """Compute sentiment scores."""
        results = self.sentiment_pipeline(texts)
        df = pd.DataFrame(results)
        df['score'] = df.apply(lambda x: x['score'] if x['label'] == 'POSITIVE' else -x['score'], axis=1)
        return df.groupby(df.index // 10).mean().reset_index(drop=True)  # Aggregate