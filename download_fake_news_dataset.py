import pandas as pd
import os

# Use your local dataset (no download errors)
DATA_PATH = "data/news.csv"
assert os.path.exists(DATA_PATH), f"Dataset not found at {DATA_PATH}"
df = pd.read_csv(DATA_PATH)
print("Loaded local dataset from ./data/news.csv")
print(df.head())
print(df["label"].value_counts())

# Example: Show a few sample texts and labels
print("Sample news headlines and labels:")
print(df[["text", "label"]].head())

# If you want to trigger BERT training, do it from the terminal:
# python train_bert.py

# No pip install or upgrade commands in this script!
