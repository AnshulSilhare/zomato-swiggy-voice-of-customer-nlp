# %% [markdown]
# # Zomato vs Swiggy — Sentiment Analysis & Sarcasm Detection
# **Fine-Tuned NLP Pipeline on 1,065 Google Play Store Reviews**
#
# **Author:** Group 6 | WeSchool — Text Analytics (QTA 404)
#
# ---
# ## Project Overview
# We scraped 1,065 real customer reviews directly from the Google Play Store for India's two biggest food delivery apps — Zomato and Swiggy. 
#
# **Pipeline Improvements in this version:**
# - **Bigram TF-IDF** feature extraction
# - **SMOTE (Synthetic Minority Over-sampling Technique)** to balance the training set (solving the minority "neutral" class problem)
# - **GridSearchCV** hyperparameter tuning
# - Focus on **Macro F1** instead of raw accuracy due to class imbalance

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from collections import Counter
from wordcloud import WordCloud
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

ZOMATO_COLOR = "#E23744"
SWIGGY_COLOR = "#FC8019"

# %% [markdown]
# ## 1. Load the Scraped Dataset

# %%
df = pd.read_csv("zomato_swiggy_reviews.csv")

print(f"Total reviews: {len(df)}")
print(f"\nBy app:")
print(df['product'].value_counts())
print(f"\nBy star rating:")
print(df['rating'].value_counts().sort_index())

# %% [markdown]
# ## 2. Data Cleaning & Text Normalization
# We lowercase, strip URLs/special characters, tokenize, and lemmatize. 
# **Key design choice:** Negation words (`not`, `never`, `cant`) are kept to preserve sentiment direction.

# %%
stop_words = set(stopwords.words('english'))
negations  = {'not','no','nor','never','nothing','nobody','neither','nowhere',
              'dont',"don't",'cant',"can't",'wont',"won't",'didnt',"didn't",
              'isnt',"isn't",'wasnt',"wasn't",'arent',"aren't",'hasnt',"hasn't"}
stop_words = stop_words - negations
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|@\w+', '', text)
    text = re.sub(r'[^a-z0-9\s!?]', '', text)
    return text.strip()

def tokenize(text):
    tokens = nltk.word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words and w.isalpha() and len(w) > 2]
    return [lemmatizer.lemmatize(w) for w in tokens]

df['cleaned_text']    = df['review_text'].apply(clean_text)
df['tokens']          = df['cleaned_text'].apply(tokenize)
df['lemmatized_text'] = df['tokens'].apply(lambda x: ' '.join(x))
df['review_length']   = df['review_text'].apply(lambda x: len(str(x)))
df['word_count']      = df['tokens'].apply(len)

# %% [markdown]
# ## 3. Exploratory Data Analysis & N-grams

# %%
all_words = [w for tokens in df['tokens'] for w in tokens]
word_freq = Counter(all_words)
trigrams_c = Counter(nltk.trigrams(all_words))

# Word Cloud
wc = WordCloud(width=1200, height=500, max_words=100, background_color='white', colormap='RdYlGn').generate(' '.join(df['lemmatized_text']))
plt.figure(figsize=(12,5))
plt.imshow(wc, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud — 1,065 Reviews', fontsize=14, fontweight='bold')
plt.show()

# Top Trigrams
top10_tri = pd.DataFrame([(' '.join(t), f) for t,f in trigrams_c.most_common(10)], columns=['Trigram','Frequency'])
plt.figure(figsize=(8,5))
sns.barplot(data=top10_tri, x='Frequency', y='Trigram', color='#C0392B')
plt.title('Top 10 Trigrams', fontweight='bold')
plt.show()

# %% [markdown]
# ## 4. Sarcasm Detection (5-Signal Heuristic)

# %%
analyzer = SentimentIntensityAnalyzer()
df['vader_score'] = df['review_text'].apply(lambda x: analyzer.polarity_scores(str(x))['compound'])

SARCASM_CUES = ["oh great","wow thanks","just what i needed","brilliant","slow clap",
                "what a surprise","good job","yeah right","as if","surely","love it",
                "amazing service","best ever","perfect app","so helpful","wonderful"]
EXAGGERATIONS = ["absolutely perfect","best app ever","flawless","masterpiece","perfection"]

def detect_sarcasm(row):
    text  = str(row['review_text']).lower()
    score = 0
    if row['rating'] >= 4 and row['vader_score'] <= -0.4: score += 2
    if row['rating'] <= 2 and row['vader_score'] >= 0.4:  score += 2
    if any(c in text for c in SARCASM_CUES):               score += 2
    if re.search(r'[!?]{3,}', text):                       score += 1
    if row['rating'] <= 2 and any(e in text for e in EXAGGERATIONS): score += 2
    return score >= 2

df['sarcasm_label'] = df.apply(detect_sarcasm, axis=1)
sarc_n = int(df['sarcasm_label'].sum())
print(f"Sarcastic reviews flagged: {sarc_n} ({sarc_n/len(df)*100:.2f}%)")

# %% [markdown]
# ## 5. Machine Learning — SMOTE + Hyperparameter Tuning
# We address the minority neutral class via SMOTE, tune Logistic Regression via GridSearch, and report **Macro F1**.

# %%
tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)
X = tfidf.fit_transform(df['lemmatized_text'])
y = df['sentiment_label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print(f"Original Training shape: {X_train.shape[0]}")
print(f"SMOTE Training shape:    {X_train_sm.shape[0]} (classes balanced)")

baseline = round(y_test.value_counts().iloc[0]/len(y_test)*100, 1)
print(f"\nMajority-class baseline: {baseline}%\n")

models = [
    ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight='balanced')),
    ("Multinomial NB",      MultinomialNB()),
    ("Linear SVC",          LinearSVC(max_iter=2000, class_weight='balanced')),
    ("Random Forest",       RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)),
    ("Gradient Boosting",   GradientBoostingClassifier(n_estimators=150, random_state=42))
]

for name, clf in models:
    clf.fit(X_train_sm, y_train_sm)
    y_pred = clf.predict(X_test)
    print(f"{name:<25} Acc: {accuracy_score(y_test, y_pred)*100:.2f}% | Macro F1: {f1_score(y_test, y_pred, average='macro')*100:.2f}%")

# %% [markdown]
# ### Tuning Logistic Regression
# We search for the best `C` parameter to optimize Macro F1.

# %%
lr_pipe = LogisticRegression(max_iter=2000, class_weight='balanced', solver='saga')
param_grid = {'C': [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(lr_pipe, param_grid, scoring='f1_macro', cv=cv, n_jobs=-1, verbose=0)
grid.fit(X_train_sm, y_train_sm)

tuned_lr = grid.best_estimator_
y_pred_tuned = tuned_lr.predict(X_test)
print(f"Tuned LR (C={grid.best_params_['C']}) -> Acc: {accuracy_score(y_test, y_pred_tuned)*100:.2f}% | Macro F1: {f1_score(y_test, y_pred_tuned, average='macro')*100:.2f}%")

print("\nClassification Report (Tuned LR):")
print(classification_report(y_test, y_pred_tuned, target_names=sorted(y.unique())))

# %% [markdown]
# ## 6. Business Insights

# %%
neg_df = df[df['sentiment_label'] == 'negative']
pct = lambda n, d: round(n/d*100, 1)
kw = {
    'Customer Support': neg_df['lemmatized_text'].str.contains('support|customer|service|response|help', case=False).sum(),
    'App Issues':       neg_df['lemmatized_text'].str.contains('app|crash|bug|error|glitch|update', case=False).sum(),
    'Delivery/Time':    neg_df['lemmatized_text'].str.contains('late|delay|slow|hour|time', case=False).sum(),
    'Refund/Payment':   neg_df['lemmatized_text'].str.contains('refund|money|payment|cancel|charge', case=False).sum(),
    'Food Quality':     neg_df['lemmatized_text'].str.contains('cold|stale|bad|quality|wrong|taste', case=False).sum(),
}
drivers = {k: pct(v, len(neg_df)) for k, v in sorted(kw.items(), key=lambda x: x[1], reverse=True)}

plt.figure(figsize=(8,4))
bars = plt.barh(list(drivers.keys()), list(drivers.values()), color=['#E74C3C','#E67E22','#3498DB','#9B59B6','#1ABC9C'])
plt.bar_label(bars, fmt='%.1f%%', padding=3, fontweight='bold')
plt.title('Key Drivers of Negative Sentiment', fontweight='bold')
plt.xlim(0, max(drivers.values())*1.2)
plt.show()
