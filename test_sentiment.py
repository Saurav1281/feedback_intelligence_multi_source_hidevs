import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import os

def test_sentiment():
    analyzer = SentimentIntensityAnalyzer()
    csv_path = r"C:\Users\Saurav\.gemini\antigravity\scratch\feedback-intelligence-system\data\sample_feedback.csv"
    
    if not os.path.exists(csv_path):
        print("CSV not found")
        return
        
    df = pd.read_csv(csv_path)
    print(f"Columns: {df.columns.tolist()}")
    
    df['scores'] = df['content'].apply(lambda x: analyzer.polarity_scores(str(x)))
    df['compound'] = df['scores'].apply(lambda x: x['compound'])
    
    print("\nResults:")
    for i, row in df.iterrows():
        print(f"Text: {row['content'][:30]}... | Compound: {row['compound']}")
    
    print(f"\nMean Compound: {df['compound'].mean()}")

if __name__ == "__main__":
    test_sentiment()
