import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from src.utils.logger import get_logger, handle_errors
import numpy as np
from typing import List

logger = get_logger("analyzer")

class FeedbackAnalyzer:
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()
        
    @handle_errors
    def analyze_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add sentiment scores, labels, and confidence to the DataFrame."""
        if df.empty:
            return df
            
        logger.info("Analyzing sentiment...")
        df['sentiment_scores'] = df['content'].apply(lambda x: self.analyzer.polarity_scores(str(x)))
        df['compound'] = df['sentiment_scores'].apply(lambda x: x['compound'])
        
        # Calculate confidence: Sentiment magnitude (0 to 1) 
        # A perfectly neutral 0 compound score has 0 confidence, highly polar has 1.0 confidence
        df['sentiment_confidence'] = df['compound'].apply(abs)
        
        def label_sentiment(score):
            if score >= 0.05: return 'Positive'
            elif score <= -0.05: return 'Negative'
            else: return 'Neutral'
            
        df['sentiment'] = df['compound'].apply(label_sentiment)
        return df

    @handle_errors
    def extract_topics(self, df: pd.DataFrame, n_topics: int = 5) -> List[str]:
        """Perform LDA topic modeling to identify recurring themes."""
        if df.empty or len(df) < 5: # Increased limit for better modeling
            return ["Insufficient data for meaningful topic modeling"]
            
        logger.info(f"Extracting {n_topics} topics...")
        # Pre-processing: simple cleaning for LDA
        clean_text = df['content'].astype(str).str.lower().str.replace(r'[^\w\s]', '', regex=True)
        
        vectorizer = CountVectorizer(stop_words='english', max_features=1000)
        doc_term_matrix = vectorizer.fit_transform(clean_text)
        
        lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
        lda.fit(doc_term_matrix)
        
        words = vectorizer.get_feature_names_out()
        topics = []
        for idx, topic in enumerate(lda.components_):
            top_words = [words[i] for i in topic.argsort()[:-6:-1]]
            topics.append(f"Topic {idx+1}: {', '.join(top_words)}")
            
        return topics

    @handle_errors
    def detect_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect statistical anomalies in sentiment or volume."""
        if df.empty or len(df) < 3:
            return pd.DataFrame()
            
        logger.info("Detecting anomalies...")
        daily = df.set_index('timestamp').resample('D').agg({
            'compound': 'mean',
            'content': 'count'
        }).rename(columns={'content': 'volume'}).fillna(0).reset_index()
        
        # Calculate Rolling Z-Score for Sentiment
        window = 7
        daily['sentiment_mean'] = daily['compound'].rolling(window=window, min_periods=1).mean()
        daily['sentiment_std'] = daily['compound'].rolling(window=window, min_periods=1).std()
        daily['sentiment_z'] = (daily['compound'] - daily['sentiment_mean']) / daily['sentiment_std'].replace(0, 0.1)
        
        # Flag anomalies where sentiment is > 1.5 standard deviations below mean
        daily['is_anomaly'] = daily['sentiment_z'] < -1.5
        
        return daily[daily['is_anomaly']]

    @handle_errors
    def prioritize_issues(self, df: pd.DataFrame) -> pd.DataFrame:
        """Identify, prioritize, and cluster negative feedback."""
        if df.empty:
            return pd.DataFrame()
            
        logger.info("Prioritizing issues with root cause logic...")
        negative_feedback = df[df['sentiment'] == 'Negative'].copy()
        
        if negative_feedback.empty:
            return pd.DataFrame()
            
        # Refined Priority Score
        negative_feedback['priority_score'] = negative_feedback.apply(
            lambda x: (abs(x['compound']) * 0.6) + ((5 - x['rating']) / 5.0 * 0.4),
            axis=1
        )
        
        # Simple Semantic Clustering (Keyword base)
        keywords = {
            'UI/UX': ['ui', 'ux', 'design', 'interface', 'look', 'button', 'layout', 'confusing'],
            'Performance': ['slow', 'lag', 'crash', 'freeze', 'speed', 'battery', 'memory', 'performance'],
            'Bugs': ['error', 'bug', 'broken', 'issue', 'fail', 'connect', 'login'],
            'Pricing': ['price', 'cost', 'expensive', 'money', 'pay', 'billing', 'subscription']
        }
        
        def assign_cluster(text):
            text = str(text).lower()
            for cluster, keys in keywords.items():
                if any(k in text for k in keys):
                    return cluster
            return 'General'
            
        negative_feedback['cluster'] = negative_feedback['content'].apply(assign_cluster)
        
        prioritized = negative_feedback.sort_values('priority_score', ascending=False).head(15)
        return prioritized[['content', 'rating', 'compound', 'source', 'date', 'sentiment_confidence', 'cluster']]
