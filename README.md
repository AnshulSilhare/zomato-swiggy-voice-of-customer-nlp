# 🍕 Zomato vs Swiggy — Sentiment Analysis & Sarcasm Detection

> **Fine-tuned NLP pipeline on 1,065 live-scraped Google Play Store reviews**

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![NLP](https://img.shields.io/badge/NLP-NLTK%20%7C%20VADER%20%7C%20TF--IDF-green)](https://nltk.org)
[![ML](https://img.shields.io/badge/ML-scikit--learn%20%7C%20SMOTE-orange)](https://scikit-learn.org)
[![Reviews](https://img.shields.io/badge/Reviews-1%2C065%20real-red)](zomato_swiggy_reviews.csv)

---

## 📌 Overview

India's food delivery market is dominated by two giants — **Zomato** and **Swiggy**. What are their customers actually saying? Which pain points keep coming up? Do customers use sarcasm to vent frustration?

This project answers these questions by building a full text analytics pipeline on **1,065 real reviews** scraped directly from the Google Play Store.

---

## 📊 Key Findings

| Metric | Value |
|--------|-------|
| Total Reviews | **1,065** |
| Zomato Reviews | 521 |
| Swiggy Reviews | 544 |
| Negative Sentiment | **57.7%** (614 reviews) |
| Zomato Negative Rate | 57.0% |
| Swiggy Negative Rate | 58.3% |
| Sarcastic Reviews Detected | **68 (6.38%)** |
| Best Model (by Macro F1) | **Multinomial NB — 50.35% Macro F1** |

### 🔥 Top Drivers of Negative Sentiment
| Pain Point | % of Negative Reviews |
|---|---|
| Customer Support | 30.3% |
| App Issues (crashes, bugs) | 29.5% |
| Delivery Delays | 27.9% |
| Refund / Payment Issues | 27.4% |
| Food Quality | 16.1% |

### 🗣️ Top Trigrams (Real Customer Phrases)
`"delivery charge high"` · `"customer support pathetic"` · `"delivery not available"` · `"worst delivery service"`

---

## 🗂️ Project Structure

```
Zomato_vs_Swiggy/
│
├── scraper.py                  # Live Google Play Store scraper
├── analysis.ipynb              # Full Jupyter Notebook with code and outputs
├── generate_assets.py          # Master script to generate all models and charts
├── zomato_swiggy_reviews.csv   # Scraped dataset (1,065 reviews)
├── summary.json                # All computed stats
│
└── charts/
    ├── chart1_sentiment_by_app.png
    ├── chart2_sentiment_pie.png
    ├── chart3_rating_distribution.png
    ├── chart4_unigrams.png
    ├── chart5_wordcloud.png
    ├── chart6_bigrams.png
    ├── chart7_trigrams.png
    ├── chart8_sarcasm_pie.png
    ├── chart9_ml_accuracy.png
    ├── chart10_confusion_matrix.png
    ├── chart11_negative_drivers.png
    └── chart12_vader_distribution.png
```

---

## 🔬 Methodology & Machine Learning Pipeline

### 1. Data Collection — Live Web Scraping
- Used `google-play-scraper` to pull reviews from India (`in`) in English
- Pulled **200 reviews per star rating (1–5)** per app to get a balanced dataset
- Filtered reviews shorter than 10 characters

### 2. Text Cleaning & Normalization
- Lowercased, removed URLs, special characters, numbers
- Tokenized with NLTK; removed stopwords
- **Kept negation words** (`not`, `never`, `cant`, `dont`) — removing them flips sentiment meaning
- Lemmatized to base forms

### 3. Sarcasm Detection (5-Signal Heuristic)
Standard lexicons fail on sarcasm like _"Wow, just 2 hours late — amazing!"_  
We implemented a 5-signal rule-based detector:

| Signal | Description |
|---|---|
| Rating–VADER Mismatch | 4–5★ with highly negative VADER score |
| Cue Phrases | "oh great", "yeah right", "slow clap", "wow thanks" |
| Excessive Punctuation | `!!!` or `???` |
| Exaggeration on 1★ | "best app ever" on a 1-star review |
| Scare Quotes | `"amazing"` around positive words |

**Result:** 68 reviews (6.38%) flagged as sarcastic

### 4. Fine-Tuned Sentiment Classification
The dataset suffers from severe class imbalance (57.7% negative vs 16.3% neutral). To handle this properly:
- Extracted features using **Bigram TF-IDF** (1,2 n-grams)
- Applied **SMOTE** (Synthetic Minority Over-sampling Technique) exclusively to the training set to balance classes
- Evaluated models using **Macro F1** rather than raw accuracy
- Tuned Logistic Regression using `GridSearchCV`

| Model | Accuracy | Macro F1 |
|---|---|---|
| **Multinomial NB** | **60.56%** | **50.35%** |
| Logistic Regression (Tuned, C=10.0) | 65.26% | 48.41% |
| Linear SVC | 64.79% | 48.17% |
| Random Forest | 67.14% | 47.69% |
| Gradient Boosting | 64.32% | 47.44% |
| *(Majority-Class Baseline)* | *57.7%* | *-* |

> *Note: While Random Forest achieved higher raw accuracy, Multinomial NB performed best on Macro F1, proving it was better at predicting the minority "neutral" class rather than just guessing negative.*

---

## 🚀 How to Run

```bash
# Clone the repo
git clone https://github.com/AnshulSilhare/zomato-swiggy-voice-of-customer-nlp.git
cd zomato-swiggy-voice-of-customer-nlp

# Install dependencies
pip install google-play-scraper nltk scikit-learn imbalanced-learn wordcloud vaderSentiment pandas matplotlib seaborn

# Step 1: Scrape fresh reviews (or use the included CSV)
python scraper.py

# Step 2: Run the full ML pipeline and generate charts
python generate_assets.py

# Step 3: Explore the notebook interactively
jupyter notebook analysis.ipynb
```

---

## 📈 Charts Preview

| Sentiment by App | Negative Drivers |
|---|---|
| ![chart1](charts/chart1_sentiment_by_app.png) | ![chart11](charts/chart11_negative_drivers.png) |

| Word Cloud | ML Accuracy & F1 |
|---|---|
| ![chart5](charts/chart5_wordcloud.png) | ![chart9](charts/chart9_ml_accuracy.png) |

---

## 📝 Insights & Recommendations

1. **Customer Support is the #1 pain point** (30.3% of negative reviews) — both apps need to reduce response times and improve resolution rates.
2. **App crashes and bugs** are the #2 issue — continuous testing before releases is critical.
3. **Delivery delays drive massive churn** — real-time ETA accuracy and partner accountability systems are needed.
4. **6.38% sarcastic reviews** would mislead naive sentiment dashboards — sarcasm-aware monitoring is essential.
5. **Both apps are nearly identical in negative rates** (Zomato 57%, Swiggy 58%) — this is a market-wide problem, not a single-company issue.

---

## 👥 Authors

Group 6 | WeSchool, Mumbai  
Text Analytics — QTA 404 (Trimester 4, 2026)
