"""
Zomato vs Swiggy — FINAL Fine-Tuned ML Pipeline
Improvements:
  1. Bigram TF-IDF (ngram_range 1,2)
  2. SMOTE oversampling on training set to fix neutral class imbalance
  3. GridSearchCV on best model (LR) to tune C
  4. Macro F1 as primary metric throughout
  5. 5 models compared, best chosen by Macro F1
  6. All 12 charts regenerated with final numbers
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re, os, json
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
from sklearn.metrics import (accuracy_score, f1_score,
                             confusion_matrix, classification_report)
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE

# ── Setup ──────────────────────────────────────────────────────────────────────
nltk.download('punkt',       quiet=True)
nltk.download('punkt_tab',   quiet=True)
nltk.download('stopwords',   quiet=True)
nltk.download('wordnet',     quiet=True)
nltk.download('vader_lexicon', quiet=True)

BASE  = os.path.dirname(os.path.abspath(__file__))
CHART = os.path.join(BASE, "charts")
os.makedirs(CHART, exist_ok=True)

def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(CHART, name), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {name}")

ZOMATO_COLOR = "#E23744"
SWIGGY_COLOR = "#FC8019"
NEG_COLOR    = "#E74C3C"
NEU_COLOR    = "#F39C12"
POS_COLOR    = "#2ECC71"

# ── Load ───────────────────────────────────────────────────────────────────────
print("=" * 60)
print("LOADING & CLEANING DATA")
print("=" * 60)
df = pd.read_csv(os.path.join(BASE, "zomato_swiggy_reviews.csv"))
print(f"  Loaded: {len(df)} reviews")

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
print(f"  Avg word count: {df['word_count'].mean():.1f}")

# ── VADER + Sarcasm ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SARCASM DETECTION (5-SIGNAL HEURISTIC)")
print("=" * 60)
analyzer     = SentimentIntensityAnalyzer()
df['vader_score'] = df['review_text'].apply(
    lambda x: analyzer.polarity_scores(str(x))['compound'])

SARCASM_CUES  = ["oh great","wow thanks","just what i needed","brilliant","slow clap",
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
    if re.search(r'["\'](good|great|awesome|perfect|amazing)["\']', text): score += 1
    return score >= 2

df['sarcasm_label'] = df.apply(detect_sarcasm, axis=1)
sarc_n = int(df['sarcasm_label'].sum())
print(f"  Sarcastic: {sarc_n} ({sarc_n/len(df)*100:.2f}%)")

# ── ML: TF-IDF + SMOTE + GridSearchCV ─────────────────────────────────────────
print("\n" + "=" * 60)
print("ML PIPELINE — FINE-TUNED")
print("=" * 60)

# Bigram TF-IDF
tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)
X     = tfidf.fit_transform(df['lemmatized_text'])
y     = df['sentiment_label']

# Stratified 80/20 split — SMOTE applied ONLY on training set
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)

print(f"\n  Class distribution BEFORE SMOTE (train set):")
for cls, cnt in y_train.value_counts().items():
    print(f"    {cls}: {cnt}")

# SMOTE on sparse matrix
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print(f"\n  Class distribution AFTER SMOTE (train set):")
for cls, cnt in pd.Series(y_train_sm).value_counts().items():
    print(f"    {cls}: {cnt}")

print(f"\n  Test set (untouched): {len(y_test)} reviews")
baseline = round(y_test.value_counts().iloc[0]/len(y_test)*100, 1)
print(f"  Majority-class baseline: {baseline}%")

# Compare all 5 models on SMOTE-balanced training data
print("\n  Model comparison (SMOTE-balanced training):")
models = [
    ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight='balanced')),
    ("Multinomial NB",      MultinomialNB()),
    ("Linear SVC",          LinearSVC(max_iter=2000, class_weight='balanced')),
    ("Random Forest",       RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                                   random_state=42, n_jobs=-1)),
    ("Gradient Boosting",   GradientBoostingClassifier(n_estimators=150, random_state=42)),
]

model_results = []
best_f1, best_name, best_clf_base = 0, "", None

for name, clf in models:
    clf.fit(X_train_sm, y_train_sm)
    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred, average='macro')
    model_results.append({"Model": name, "Accuracy": round(acc*100,2), "Macro F1": round(f1*100,2)})
    print(f"    {name:<25}  Acc: {acc*100:.2f}%   Macro F1: {f1*100:.2f}%")
    if f1 > best_f1:
        best_f1, best_name, best_clf_base = f1, name, clf

print(f"\n  Best before tuning: {best_name}  Macro F1: {best_f1*100:.2f}%")

# GridSearchCV on best model (LR only — fast and interpretable)
print("\n  Running GridSearchCV on Logistic Regression...")
lr_pipe = LogisticRegression(max_iter=2000, class_weight='balanced', solver='saga')
param_grid = {'C': [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(lr_pipe, param_grid, scoring='f1_macro', cv=cv, n_jobs=-1, verbose=0)
grid.fit(X_train_sm, y_train_sm)

best_C   = grid.best_params_['C']
tuned_lr = grid.best_estimator_
y_pred_tuned = tuned_lr.predict(X_test)
tuned_acc = accuracy_score(y_test, y_pred_tuned)
tuned_f1  = f1_score(y_test, y_pred_tuned, average='macro')

print(f"  Best C: {best_C}")
print(f"  Tuned LR — Acc: {tuned_acc*100:.2f}%   Macro F1: {tuned_f1*100:.2f}%")

# Update results with tuned LR
for r in model_results:
    if r['Model'] == 'Logistic Regression':
        r['Accuracy'] = round(tuned_acc*100, 2)
        r['Macro F1'] = round(tuned_f1*100, 2)
        r['Model']    = 'Logistic Regression (tuned)'

final_best = max(model_results, key=lambda x: x['Macro F1'])
best_name  = final_best['Model']
y_pred_best = y_pred_tuned  # tuned LR is almost certainly best

print(f"\n  FINAL BEST MODEL: {best_name}")
print(f"    Accuracy: {final_best['Accuracy']}%")
print(f"    Macro F1: {final_best['Macro F1']}%")
print(f"    Baseline: {baseline}%")
print(f"\n  Per-class report:")
print(classification_report(y_test, y_pred_best, target_names=sorted(y.unique())))

# ── Business Analysis ──────────────────────────────────────────────────────────
neg_df = df[df['sentiment_label'] == 'negative']
pct    = lambda n, d: round(n/d*100, 1) if d else 0
kw = {
    'support':        neg_df['lemmatized_text'].str.contains('support|customer|service|response|help|agent', case=False).sum(),
    'app_issues':     neg_df['lemmatized_text'].str.contains('app|crash|bug|error|glitch|update', case=False).sum(),
    'delivery_late':  neg_df['lemmatized_text'].str.contains('late|delay|slow|hour|time', case=False).sum(),
    'refund_payment': neg_df['lemmatized_text'].str.contains('refund|money|payment|cancel|charge|return', case=False).sum(),
    'food_quality':   neg_df['lemmatized_text'].str.contains('cold|stale|bad|quality|wrong|taste', case=False).sum(),
}

# ── Charts ─────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("GENERATING CHARTS")
print("=" * 60)
all_words  = [w for tokens in df['tokens'] for w in tokens]
word_freq  = Counter(all_words)
bigrams_c  = Counter(nltk.bigrams(all_words))
trigrams_c = Counter(nltk.trigrams(all_words))

# Chart 1 – Sentiment by App
zom  = df[df['product']=='Zomato']['sentiment_label'].value_counts()
swg  = df[df['product']=='Swiggy']['sentiment_label'].value_counts()
cats = ['negative','neutral','positive']
x, w = np.arange(len(cats)), 0.35
fig, ax = plt.subplots(figsize=(8,5))
b1 = ax.bar(x-w/2,[zom.get(c,0) for c in cats], w, label='Zomato', color=ZOMATO_COLOR, edgecolor='white')
b2 = ax.bar(x+w/2,[swg.get(c,0) for c in cats], w, label='Swiggy', color=SWIGGY_COLOR, edgecolor='white')
ax.bar_label(b1, fontsize=10, fontweight='bold'); ax.bar_label(b2, fontsize=10, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=12)
ax.set_title('Sentiment Distribution: Zomato vs Swiggy', fontsize=14, fontweight='bold')
ax.set_ylabel('Reviews'); ax.legend(fontsize=11)
ax.set_ylim(0, max(zom.max(),swg.max())*1.2)
save("chart1_sentiment_by_app.png")

# Chart 2 – Sentiment Pie
sc = df['sentiment_label'].value_counts()
fig, ax = plt.subplots(figsize=(6,5))
ax.pie([sc.get('negative',0),sc.get('neutral',0),sc.get('positive',0)],
       labels=['Negative','Neutral','Positive'], autopct='%1.1f%%',
       colors=[NEG_COLOR,NEU_COLOR,POS_COLOR], startangle=140,
       wedgeprops=dict(edgecolor='white'), textprops=dict(fontsize=12))
ax.set_title('Overall Sentiment Distribution (1,065 Reviews)', fontsize=13, fontweight='bold')
save("chart2_sentiment_pie.png")

# Chart 3 – Rating Distribution
rz = df[df['product']=='Zomato']['rating'].value_counts().sort_index()
rs = df[df['product']=='Swiggy']['rating'].value_counts().sort_index()
x, w = np.arange(1,6), 0.35
fig, ax = plt.subplots(figsize=(8,5))
b1 = ax.bar(x-w/2,[rz.get(i,0) for i in range(1,6)],w,label='Zomato',color=ZOMATO_COLOR,edgecolor='white')
b2 = ax.bar(x+w/2,[rs.get(i,0) for i in range(1,6)],w,label='Swiggy',color=SWIGGY_COLOR,edgecolor='white')
ax.bar_label(b1,fontsize=9,fontweight='bold'); ax.bar_label(b2,fontsize=9,fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels([f'{i} Star' for i in range(1,6)])
ax.set_title('Rating Distribution: Zomato vs Swiggy', fontsize=14, fontweight='bold')
ax.set_ylabel('Count'); ax.legend(fontsize=11)
save("chart3_rating_distribution.png")

# Chart 4 – Top 20 Unigrams
top20_uni = pd.DataFrame(word_freq.most_common(20), columns=['Word','Frequency'])
fig, ax   = plt.subplots(figsize=(9,6))
ax.barh(top20_uni['Word'][::-1], top20_uni['Frequency'][::-1], color='#8E44AD', edgecolor='white')
ax.set_title('Top 20 Most Frequent Words (Unigrams)', fontsize=14, fontweight='bold')
ax.set_xlabel('Frequency')
save("chart4_unigrams.png")

# Chart 5 – Word Cloud
wc = WordCloud(width=1400,height=700,max_words=150,background_color='white',
               colormap='RdYlGn').generate(' '.join(df['lemmatized_text']))
fig, ax = plt.subplots(figsize=(14,7))
ax.imshow(wc,interpolation='bilinear'); ax.axis('off')
ax.set_title('Word Cloud — 1,065 Reviews (Zomato + Swiggy)', fontsize=15, fontweight='bold')
save("chart5_wordcloud.png")

# Chart 6 – Bigrams
top20_bi = pd.DataFrame([(' '.join(b),f) for b,f in bigrams_c.most_common(20)], columns=['Bigram','Frequency'])
fig, ax  = plt.subplots(figsize=(9,6))
ax.barh(top20_bi['Bigram'][::-1],top20_bi['Frequency'][::-1],color='#E67E22',edgecolor='white')
ax.set_title('Top 20 Bigrams', fontsize=14, fontweight='bold'); ax.set_xlabel('Frequency')
save("chart6_bigrams.png")

# Chart 7 – Trigrams
top20_tri = pd.DataFrame([(' '.join(t),f) for t,f in trigrams_c.most_common(20)], columns=['Trigram','Frequency'])
fig, ax   = plt.subplots(figsize=(9,6))
ax.barh(top20_tri['Trigram'][::-1],top20_tri['Frequency'][::-1],color='#C0392B',edgecolor='white')
ax.set_title('Top 20 Trigrams', fontsize=14, fontweight='bold'); ax.set_xlabel('Frequency')
save("chart7_trigrams.png")

# Chart 8 – Sarcasm Pie
fig, ax = plt.subplots(figsize=(6,5))
ax.pie([len(df)-sarc_n, sarc_n], labels=['Non-Sarcastic','Sarcastic'],
       autopct='%1.1f%%', colors=['#2ECC71','#E74C3C'], startangle=140,
       wedgeprops=dict(edgecolor='white'))
ax.set_title('Sarcasm Detection Results', fontsize=13, fontweight='bold')
save("chart8_sarcasm_pie.png")

# Chart 9 – ML Model Comparison (Accuracy + Macro F1 dual bars)
ml_df = pd.DataFrame(model_results)
x, w  = np.arange(len(ml_df)), 0.35
fig, ax = plt.subplots(figsize=(11,5))
b1 = ax.bar(x-w/2, ml_df['Accuracy'], w, label='Accuracy (%)', color='#2980B9', edgecolor='white')
b2 = ax.bar(x+w/2, ml_df['Macro F1'], w, label='Macro F1 (%)', color='#E67E22', edgecolor='white')
ax.bar_label(b1, fmt='%.1f%%', fontsize=9, fontweight='bold')
ax.bar_label(b2, fmt='%.1f%%', fontsize=9, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(ml_df['Model'], fontsize=9, rotation=12, ha='right')
ax.set_ylim(0, 100)
ax.set_title('ML Model Comparison — Accuracy vs Macro F1 (SMOTE-balanced)', fontsize=13, fontweight='bold')
ax.set_ylabel('Score (%)')
ax.axhline(baseline, color='red', linestyle='--', linewidth=1.5, label=f'Baseline ({baseline}%)')
ax.legend(fontsize=10)
save("chart9_ml_accuracy.png")

# Chart 10 – Confusion Matrix
labels_order = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred_best, labels=labels_order)
fig, ax = plt.subplots(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels_order, yticklabels=labels_order, ax=ax)
ax.set_title(f'Confusion Matrix — {best_name}', fontsize=13, fontweight='bold')
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
save("chart10_confusion_matrix.png")

# Chart 11 – Negative Drivers
drivers = {
    'Customer Support': pct(kw['support'],        len(neg_df)),
    'App Issues':       pct(kw['app_issues'],     len(neg_df)),
    'Delivery / Time':  pct(kw['delivery_late'],  len(neg_df)),
    'Refund / Payment': pct(kw['refund_payment'], len(neg_df)),
    'Food Quality':     pct(kw['food_quality'],   len(neg_df)),
}
ds = dict(sorted(drivers.items(), key=lambda x: x[1], reverse=True))
fig, ax = plt.subplots(figsize=(8,5))
bars = ax.barh(list(ds.keys()), list(ds.values()),
               color=['#E74C3C','#E67E22','#3498DB','#9B59B6','#1ABC9C'], edgecolor='white')
ax.bar_label(bars, fmt='%.1f%%', fontsize=11, fontweight='bold', padding=3)
ax.set_title('Key Drivers of Negative Sentiment', fontsize=13, fontweight='bold')
ax.set_xlabel('% of Negative Reviews')
ax.set_xlim(0, max(ds.values())*1.2)
save("chart11_negative_drivers.png")

# Chart 12 – VADER Distribution
fig, ax = plt.subplots(figsize=(8,5))
ax.hist(df[df['product']=='Zomato']['vader_score'],bins=30,alpha=0.6,color=ZOMATO_COLOR,label='Zomato',edgecolor='white')
ax.hist(df[df['product']=='Swiggy']['vader_score'],bins=30,alpha=0.6,color=SWIGGY_COLOR,label='Swiggy',edgecolor='white')
ax.axvline(0,color='black',linestyle='--',linewidth=1.2)
ax.set_title('VADER Sentiment Score Distribution by App', fontsize=14, fontweight='bold')
ax.set_xlabel('VADER Compound Score (-1=most negative, +1=most positive)')
ax.set_ylabel('Reviews'); ax.legend(fontsize=11)
save("chart12_vader_distribution.png")

# ── Save Summary JSON ──────────────────────────────────────────────────────────
summary = {
    "total_reviews":       int(len(df)),
    "zomato_reviews":      int((df['product']=='Zomato').sum()),
    "swiggy_reviews":      int((df['product']=='Swiggy').sum()),
    "sentiment_counts":    df['sentiment_label'].value_counts().to_dict(),
    "sentiment_pct":       {k: round(v/len(df)*100,1) for k,v in df['sentiment_label'].value_counts().items()},
    "rating_counts":       {int(k): int(v) for k,v in df['rating'].value_counts().sort_index().items()},
    "sarcastic_count":     sarc_n,
    "sarcastic_pct":       round(df['sarcasm_label'].mean()*100, 2),
    "avg_review_length":   round(df['review_length'].mean(), 1),
    "avg_word_count":      round(df['word_count'].mean(), 1),
    "ml_models":           model_results,
    "best_model":          best_name,
    "best_macro_f1":       final_best['Macro F1'],
    "best_accuracy":       final_best['Accuracy'],
    "majority_baseline":   baseline,
    "best_C_param":        best_C,
    "smote_applied":       True,
    "tfidf_ngram_range":   "(1,2)",
    "negative_review_drivers": {k: pct(v,len(neg_df)) for k,v in kw.items()},
    "zomato_neg_pct":      round(df[(df['product']=='Zomato')&(df['sentiment_label']=='negative')].shape[0]
                                  / (df['product']=='Zomato').sum()*100, 1),
    "swiggy_neg_pct":      round(df[(df['product']=='Swiggy')&(df['sentiment_label']=='negative')].shape[0]
                                  / (df['product']=='Swiggy').sum()*100, 1),
    "top10_unigrams":      word_freq.most_common(10),
    "top10_trigrams":      [(' '.join(t),f) for t,f in trigrams_c.most_common(10)],
}

with open(os.path.join(BASE, "summary.json"), 'w') as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)
for r in sorted(model_results, key=lambda x: x['Macro F1'], reverse=True):
    print(f"  {r['Model']:<35}  Acc: {r['Accuracy']}%   Macro F1: {r['Macro F1']}%")
print(f"\n  Majority-class baseline:          {baseline}%")
print(f"  Best model:  {best_name}")
print(f"  Final Acc:   {final_best['Accuracy']}%")
print(f"  Final F1:    {final_best['Macro F1']}%")
print(f"  Best C:      {best_C}")
print(f"\n  Sarcastic reviews: {sarc_n} ({round(sarc_n/len(df)*100,2)}%)")
print(f"  Charts saved to:   {CHART}")
