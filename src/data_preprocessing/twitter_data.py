"""
Data collection script for news sentiment as a proxy for Twitter data.
Collects recent news headlines for candidates and assigns sentiment.
"""

import pandas as pd
import os
import requests
import xml.etree.ElementTree as ET
from datetime import datetime

def collect_twitter_data():
    """Collect News data as proxy for Twitter sentiment for Nigerian election candidates."""
    try:
        # Test internet connection
        requests.get('https://news.google.com/', timeout=10)
    except requests.exceptions.RequestException:
        raise ConnectionError(
            "No internet connection. Please check your connection and try again."
        )

    # Search queries for major candidates
    candidates = ['Tinubu', 'Atiku', 'Peter Obi']

    all_tweets = []

    # Basic sentiment analysis (simple keyword-based)
    positive_words = ['good', 'great', 'excellent', 'support', 'win', 'best', 'hope', 'victory', 'lead', 'ahead', 'endorse']
    negative_words = ['bad', 'terrible', 'worst', 'corrupt', 'fail', 'disappoint', 'lose', 'behind', 'reject', 'scandal', 'probe']

    def simple_sentiment(text):
        text_lower = text.lower()
        pos_count = sum(1 for word in positive_words if word in text_lower)
        neg_count = sum(1 for word in negative_words if word in text_lower)
        if pos_count > neg_count:
            return 1  # Positive
        elif neg_count > pos_count:
            return 0  # Negative
        else:
            return 0.5  # Neutral

    for candidate in candidates:
        try:
            url = f"https://news.google.com/rss/search?q={candidate}+Nigeria+Election&hl=en-NG&gl=NG&ceid=NG:en"
            response = requests.get(url, timeout=15)
            response.raise_for_status()
            
            root = ET.fromstring(response.content)
            
            for item in root.findall('.//item')[:30]:  # limit to 30 recent news
                title = item.find('title').text
                pub_date = item.find('pubDate').text
                
                try:
                    # Strip time zone to easily parse
                    pub_date_clean = " ".join(pub_date.split(" ")[:-1])
                    dt = datetime.strptime(pub_date_clean, "%a, %d %b %Y %H:%M:%S")
                except:
                    dt = datetime.now()
                
                all_tweets.append({
                    'date': dt,
                    'candidate': candidate,
                    'text': title,  # we use title as tweet text
                    'likes': 0,
                    'retweets': 0
                })
        except Exception as e:
            print(f"Error fetching news for {candidate}: {e}")
            continue

    if not all_tweets:
        raise ValueError("No news headlines found.")

    df = pd.DataFrame(all_tweets)
    df['sentiment'] = df['text'].apply(simple_sentiment)

    # Save to CSV
    output_path = os.path.join('data', 'raw', 'twitter_sentiment.csv')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"News sentiment data saved to {output_path} (acting as twitter_sentiment proxy)")

    return df

if __name__ == "__main__":
    collect_twitter_data()