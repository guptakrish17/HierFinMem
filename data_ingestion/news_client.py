import requests
from newsapi import NewsApiClient
from typing import List, Dict
from datetime import datetime

class NewsDataIngest:
    def __init__(self, api_key: str):
        self.client = NewsApiClient(api_key=api_key)

    def fetch_news(self, query: str = "bitcoin", from_param: str = None, to: str = None,
                   language: str = "en", sort_by: str = "publishedAt", page_size: int = 100) -> List[Dict]:
        """Fetch news articles."""
        articles = self.client.get_everything(
            q=query,
            from_param=from_param,
            to=to,
            language=language,
            sort_by=sort_by,
            page_size=page_size
        )
        return articles['articles']