# train_model.py
import os
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import re
import numpy as np
from scipy.sparse import csr_matrix

# 1️⃣ Load your dataset
DATA_PATH = "data/news.csv"
assert os.path.exists(DATA_PATH), f"Dataset not found at {DATA_PATH}"
df1 = pd.read_csv(DATA_PATH)

# 1️⃣.1 Load Kaggle Fake and True datasets
external_path_fake = "data/Fake.csv"
external_path_true = "data/True.csv"
dfs = []

if os.path.exists(external_path_fake):
    df_fake = pd.read_csv(external_path_fake)
    if "text" in df_fake.columns:
        df_fake["text"] = df_fake["text"]
    elif "title" in df_fake.columns:
        df_fake["text"] = df_fake["title"]
    df_fake["label"] = "FAKE"
    dfs.append(df_fake[["text", "label"]])

if os.path.exists(external_path_true):
    df_true = pd.read_csv(external_path_true)
    if "text" in df_true.columns:
        df_true["text"] = df_true["text"]
    elif "title" in df_true.columns:
        df_true["text"] = df_true["title"]
    df_true["label"] = "REAL"
    dfs.append(df_true[["text", "label"]])

# Add your own data
dfs.append(df1[["text", "label"]])
df = pd.concat(dfs, ignore_index=True)
print(f"Merged dataset shape: {df.shape}")

# Optional: Remove duplicates
df = df.drop_duplicates(subset="text")

# Balance FAKE and REAL samples
if "FAKE" in df["label"].values and "REAL" in df["label"].values:
    min_count = min(df["label"].value_counts()["FAKE"], df["label"].value_counts()["REAL"])
    df_fake_balanced = df[df["label"] == "FAKE"].sample(n=min_count, random_state=42)
    df_real_balanced = df[df["label"] == "REAL"].sample(n=min_count, random_state=42)
    df = pd.concat([df_fake_balanced, df_real_balanced], ignore_index=True)
    print(f"Balanced dataset shape: {df.shape}")
    print("Class counts after balancing:")
    print(df["label"].value_counts())

# Save merged and balanced dataset for reference
df.to_csv("data/news_merged.csv", index=False)

# 2️⃣ Encode labels (FAKE -> 0, REAL -> 1)
le = LabelEncoder()
df["label_enc"] = le.fit_transform(df["label"])
print("Label mapping:", dict(zip(le.classes_, le.transform(le.classes_))))
os.makedirs("model", exist_ok=True)
joblib.dump(le, "model/label_encoder.pkl")

# 3️⃣ Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["clean_text"] = df["text"].apply(clean_text)

# 4️⃣ Train-test split
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df["clean_text"].tolist(), df["label_enc"].tolist(), test_size=0.2, random_state=42
)

# 5️⃣ TF-IDF Vectorizer (advanced)
vectorizer = TfidfVectorizer(
    ngram_range=(1,3),
    max_features=10000,
    stop_words='english',
    min_df=2,
    max_df=0.95
)
X_train = vectorizer.fit_transform(train_texts)
X_test = vectorizer.transform(test_texts)
joblib.dump(vectorizer, "model/vectorizer.pkl")

# 6️⃣ Classifier (Random Forest)
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, train_labels)
joblib.dump(clf, "model/fake_news_model.pkl")

# 6️⃣ Evaluation
preds = clf.predict(X_test)
print("\nClassification Report:")
print(classification_report(test_labels, preds, target_names=le.classes_))
print(f"Accuracy: {accuracy_score(test_labels, preds):.4f}")

# 7️⃣ Direct sample prediction test (debug)
sample_texts = [
    "NASA confirms water has been found on Mars",
    "5G towers are spreading coronavirus, experts reveal",
    "India wins the Cricket World Cup after a thrilling final",
    "Celebrity claims drinking bleach cures COVID-19"
]
print("\nDirect sample prediction test:")
for text in sample_texts:
    cleaned = clean_text(text)
    X_sample = vectorizer.transform([cleaned])
    pred = clf.predict(X_sample)
    label = le.inverse_transform(pred)[0]
    if hasattr(clf, 'predict_proba'):
        conf = clf.predict_proba(X_sample)[0].max()
    else:
        conf = None
    print(f"Text: {text}\nPredicted: {label}, Confidence: {conf}\n")

# ✅ NEW: Save a sample of the training data for SHAP Explainer
# We'll save a small, dense array to make SHAP initialization faster
# and to avoid the complexities of sparse matrices.
sample_size = 500
if X_train.shape[0] > sample_size:
    # Get a random sample of indices
    random_indices = np.random.choice(X_train.shape[0], sample_size, replace=False)
    # Convert the sparse matrix sample to a dense array
    background_data_for_shap = X_train[random_indices].toarray()
    joblib.dump(background_data_for_shap, "model/shap_background_data.pkl")
    print(f"✅ SHAP background data saved successfully! Shape: {background_data_for_shap.shape}")
else:
    print("Not enough training data to create SHAP background sample. Skipping.")

print("✅ Scikit-learn model, vectorizer, and label encoder saved successfully!")