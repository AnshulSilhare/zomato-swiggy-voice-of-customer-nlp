"""
Zomato vs Swiggy - Google Play Store Review Scraper
Scrapes real reviews for both apps using google-play-scraper
"""
import pandas as pd
from google_play_scraper import Sort, reviews
import time
import os

# App IDs on Google Play Store
APPS = {
    "Zomato":  "com.application.zomato",
    "Swiggy":  "in.swiggy.android",
}

# How many reviews per star rating per app
REVIEWS_PER_STAR = 200   # 200 x 5 stars x 2 apps = ~2000 target

all_reviews = []

for app_name, app_id in APPS.items():
    print(f"\n{'='*50}")
    print(f"Scraping: {app_name} ({app_id})")
    print(f"{'='*50}")
    
    for star in range(1, 6):
        print(f"  Star {star}: ", end="", flush=True)
        try:
            result, _ = reviews(
                app_id,
                lang='en',
                country='in',
                sort=Sort.NEWEST,
                count=REVIEWS_PER_STAR,
                filter_score_with=star
            )
            
            for r in result:
                text = r.get('content', '')
                if not text or len(str(text).strip()) < 10:
                    continue
                    
                all_reviews.append({
                    'review_id': r.get('reviewId', ''),
                    'product': app_name,
                    'review_text': str(text).strip(),
                    'rating': star,
                    'source': 'Google Play Store',
                    'scraped_at': pd.Timestamp.now().isoformat(),
                })
            
            print(f"{len(result)} fetched, {sum(1 for r in result if r.get('content') and len(str(r['content']).strip()) >= 10)} kept")
            
        except Exception as e:
            print(f"Error: {e}")
        
        time.sleep(2)  # Be polite

# Build DataFrame
df = pd.DataFrame(all_reviews)

# Add sentiment labels from star ratings
def label_sentiment(rating):
    if rating <= 2: return 'negative'
    elif rating == 3: return 'neutral'
    else: return 'positive'

df['sentiment_label'] = df['rating'].apply(label_sentiment)

# Add basic sarcasm flag (will be refined in analysis)
df['is_sarcastic'] = False

# Summary
print(f"\n{'='*50}")
print(f"SCRAPING COMPLETE")
print(f"{'='*50}")
print(f"Total reviews: {len(df)}")
print(f"\nBy app:")
print(df['product'].value_counts().to_string())
print(f"\nBy sentiment:")
print(df['sentiment_label'].value_counts().to_string())
print(f"\nBy rating:")
print(df['rating'].value_counts().sort_index().to_string())

# Save
out_path = os.path.join(os.path.dirname(__file__), "zomato_swiggy_reviews.csv")
df.to_csv(out_path, index=False)
print(f"\nSaved to: {out_path}")
