import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

import matplotlib

df = pd.read_csv(r"C:\Users\User\Desktop\BachelorThesis\datasets\transcripts.csv")
print(df.head())

model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1,2))),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

X = df[["transcript", "duration_sec", "likes", "comments"]]
y = df["target_label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

preprocessor = ColumnTransformer(
    transformers=[
        ("text", TfidfVectorizer(max_features=3000, ngram_range=(1,2)), "transcript"),
        ("num", StandardScaler(), ["duration_sec", "likes", "comments"])
    ]
)

# full pipeline
model = Pipeline([
    ("preprocess", preprocessor),
    ("clf", LogisticRegression(max_iter=1000))
])

# train
model.fit(X_train, y_train)

# predict
y_pred = model.predict(X_test)

print(X_test)
print(y_pred)
