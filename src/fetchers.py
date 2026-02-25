import pandas as pd
import feedparser
from google_play_scraper import Sort, reviews
from datetime import datetime
import os
import time
from typing import List, Dict
from src.utils.logger import get_logger, retry_on_failure, handle_errors

logger = get_logger("fetchers")

class FeedbackFetcher:
    def __init__(self):
        self.last_mapping = {}
    @handle_errors
    @retry_on_failure(retries=3, delay=5)
    def fetch_google_play(self, app_id: str, count: int = 100) -> List[Dict]:
        """Fetch reviews from Google Play Store."""
        logger.info(f"Fetching {count} reviews from Google Play Store for {app_id}")
        result, _ = reviews(
            app_id,
            lang='en',
            country='us',
            sort=Sort.NEWEST,
            count=count
        )
        
        parsed_reviews = []
        for r in result:
            parsed_reviews.append({
                'source': 'Google Play',
                'id': r['reviewId'],
                'user': r['userName'],
                'rating': r['score'],
                'content': r['content'],
                'date': r['at'].strftime('%Y-%m-%d %H:%M:%S'),
                'timestamp': r['at']
            })
        return parsed_reviews

    @handle_errors
    @retry_on_failure(retries=3, delay=5)
    def fetch_app_store(self, app_id: str) -> List[Dict]:
        """Fetch reviews from App Store via RSS."""
        logger.info(f"Fetching reviews from App Store for {app_id}")
        # RSS URL format: https://itunes.apple.com/us/rss/customerreviews/id=<app_id>/json
        rss_url = f"https://itunes.apple.com/us/rss/customerreviews/id={app_id}/sortby=mostrecent/json"
        
        # We'll use a standard request or feedparser
        import requests
        response = requests.get(rss_url)
        if response.status_code != 200:
            logger.error(f"Failed to fetch App Store reviews: {response.status_code}")
            return []
            
        data = response.json()
        entries = data.get('feed', {}).get('entry', [])
        
        parsed_reviews = []
        # First entry is often metadata, skip or check type
        for entry in entries:
            if 'im:rating' not in entry: continue
            
            parsed_reviews.append({
                'source': 'App Store',
                'id': entry.get('id', {}).get('label'),
                'user': entry.get('author', {}).get('name', {}).get('label'),
                'rating': int(entry.get('im:rating', {}).get('label')),
                'content': entry.get('content', {}).get('label'),
                'date': entry.get('updated', {}).get('label'),
                'timestamp': datetime.fromisoformat(entry.get('updated', {}).get('label').replace('Z', '+00:00'))
            })
        return parsed_reviews

    @handle_errors
    def load_csv(self, file_path: str) -> List[Dict]:
        """Load external feedback from CSV with intelligent column mapping."""
        if not os.path.exists(file_path):
            logger.warning(f"File {file_path} does not exist.")
            return []
            
        df = pd.read_csv(file_path)
        # Strip whitespace from column names
        df.columns = [col.strip() for col in df.columns]
        logger.info(f"Loading CSV from {file_path}. Normalized columns: {df.columns.tolist()}")
        
        # Robust Mapping logic
        mapping = {
            'content': ['content', 'text', 'comment', 'review', 'Review Content', 'body', 'description', 'message'],
            'rating': ['rating', 'score', 'stars', 'Rating', 'star_rating', 'value'],
            'user': ['user', 'username', 'author', 'User Name', 'display_name', 'name', 'user_name'],
            'date': ['date', 'timestamp', 'at', 'Review Date', 'created_at', 'updated_at', 'time', 'review_date']
        }
        
        def find_best_match(target_key):
            # Try exact match first (case-insensitive)
            normalized_cols = {col.lower(): col for col in df.columns}
            options = [opt.lower() for opt in mapping[target_key]]
            
            for opt in options:
                if opt in normalized_cols:
                    logger.info(f"Exact match found for {target_key}: {normalized_cols[opt]}")
                    return normalized_cols[opt]
            
            # Try fuzzy/substring match
            potential_matches = []
            for col in df.columns:
                col_lower = col.lower()
                for opt in options:
                    if opt in col_lower:
                        potential_matches.append(col)
                        break
            
            if not potential_matches:
                return None
                
            # If it's a content column, prioritize the one with actual text
            if target_key == 'content':
                best_col = potential_matches[0]
                max_avg_len = 0
                for col in potential_matches:
                    avg_len = df[col].astype(str).str.len().mean()
                    if avg_len > max_avg_len:
                        max_avg_len = avg_len
                        best_col = col
                logger.info(f"Fuzzy matching content column. Picked '{best_col}' based on length.")
                return best_col
                
            logger.info(f"Fuzzy matching {target_key} column. Picked '{potential_matches[0]}'")
            return potential_matches[0]

        # Robust Mapping logic
        c_col, r_col, u_col, d_col = None, None, None, None
        
        c_col = find_best_match('content')
        r_col = find_best_match('rating')
        u_col = find_best_match('user')
        d_col = find_best_match('date')

        self.last_mapping = {
            'content': c_col,
            'rating': r_col,
            'user': u_col,
            'date': d_col
        }
        
        # --- Metadata Extraction ---
        metadata_mapping = {
            'app_name': ['app_name', 'project', 'application', 'App Name'],
            'google_play_id': ['google_play_id', 'play_store_id', 'bundle_id', 'package_name', 'Google Play ID'],
            'app_store_id': ['app_store_id', 'ios_id', 'itunes_id', 'apple_id', 'App Store ID']
        }
        
        detected_metadata = {}
        for key, opts in metadata_mapping.items():
            for col in df.columns:
                if any(opt.lower() in col.lower() for opt in opts):
                    # Take the most frequent value (usually it's the same for all rows)
                    val = df[col].mode().iloc[0] if not df[col].empty else None
                    if val and str(val).lower() != 'nan':
                        detected_metadata[key] = str(val)
                    break
        self.last_metadata = detected_metadata

        # Emergency Fallback: If content not found, find the column with the longest average string length
        if not c_col:
            logger.info("Content column not found by name. Attempting auto-detection by length...")
            best_c = None
            max_len = 0
            for col in df.columns:
                try:
                    avg_len = df[col].astype(str).str.len().mean()
                    if avg_len > max_len:
                        max_len = avg_len
                        best_c = col
                except: continue
            c_col = best_c
            if c_col: logger.info(f"Auto-detected content column: {c_col}")

        # Emergency Fallback: If rating not found, find a column with numeric values 1-5
        if not r_col:
            logger.info("Rating column not found by name. Attempting auto-detection by distribution...")
            for col in df.columns:
                try:
                    num_col = pd.to_numeric(df[col], errors='coerce')
                    if num_col.dropna().between(1, 10).all() or (num_col.dropna().max() <= 10 and num_col.dropna().min() >= 0):
                        r_col = col
                        break
                except: continue
            if r_col: logger.info(f"Auto-detected rating column: {r_col}")

        parsed = []
        for i, row in df.iterrows():
            # Mandatory content check
            content = str(row[c_col]).strip() if c_col else ""
            if not content or content.lower() == "nan": 
                continue 
            
            # Robust rating parsing
            raw_rating = row[r_col] if r_col else "0"
            rating = 0
            if r_col:
                try:
                    # Direct conversion
                    rating = pd.to_numeric(raw_rating, errors='coerce')
                    # Fallback for strings like "5 stars" or "4/5"
                    if pd.isna(rating):
                        import re
                        match = re.search(r'(\d+)', str(raw_rating))
                        if match:
                            rating = float(match.group(1))
                        else:
                            rating = 0
                except:
                    rating = 0
            
            # Normalize 0-10 or 0-100 scales to 1-5 if needed
            # (Basic heuristic: if it's > 5, it might be a 10 or 100 scale)
            if rating > 5 and rating <= 10: rating = rating / 2
            elif rating > 10: rating = (rating / 100) * 5
            
            user = str(row[u_col]) if u_col else "Anonymous"
            date_val = row[d_col] if d_col else datetime.now()
            
            parsed.append({
                'source': 'CSV Import',
                'id': f'csv_{i}_{int(time.time())}',
                'user': user,
                'rating': float(rating),
                'content': content,
                'date': str(date_val),
                'timestamp': pd.to_datetime(date_val, errors='coerce')
            })
        
        logger.info(f"Successfully parsed {len(parsed)} reviews from CSV.")
        return parsed

    def aggregate(self, play_id=None, app_id=None, csv_path=None) -> pd.DataFrame:
        """Aggregate all sources into a single DataFrame."""
        all_data = []
        
        # Reset metadata tracker
        self.last_metadata = {}
        
        # Load CSV first to check for metadata
        if csv_path:
            csv_data = self.load_csv(csv_path)
            for item in csv_data: item['source'] = 'CSV'
            all_data.extend(csv_data)
            
            # Use metadata from CSV if not explicitly provided
            if not play_id and self.last_metadata.get('google_play_id'):
                play_id = self.last_metadata.get('google_play_id')
                logger.info(f"Using Google Play ID from CSV: {play_id}")
            if not app_id and self.last_metadata.get('app_store_id'):
                app_id = self.last_metadata.get('app_store_id')
                logger.info(f"Using App Store ID from CSV: {app_id}")

        if play_id and play_id.strip():
            data = self.fetch_google_play(play_id)
            if data: all_data.extend(data)
        if app_id and app_id.strip():
            data = self.fetch_app_store(app_id)
            if data: all_data.extend(data)
            
        if not all_data:
            return pd.DataFrame()
            
        df = pd.DataFrame(all_data)
        # Normalize timestamps
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
        return df
