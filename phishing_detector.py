import pandas as pd
import re
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.naive_bayes import MultinomialNB

data = {
    "text": [
        "Click here to reset password",
        "Verify your bank account now",
        "Win money now click here",
        "Meeting at 10am",
        "Project report attached",
        "Lunch tomorrow?",
    ],
    "label": ["phishing","phishing","phishing","safe","safe","safe"]
}

df = pd.DataFrame(data)

def extract_features(text):
    text = text.lower()
    return {
        "has_url": int(bool(re.search(r"http", text))),
        "keywords": sum(word in text for word in ["click","urgent","bank","password"])
    }

feature_df = df["text"].apply(extract_features).apply(pd.Series)

vectorizer = TfidfVectorizer()
X_text = vectorizer.fit_transform(df["text"]).toarray()

X = np.hstack((X_text, feature_df.values))
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

email = input("Enter email: ")
feat = extract_features(email)
feat_df = pd.DataFrame([feat])
text_vec = vectorizer.transform([email]).toarray()
final = np.hstack((text_vec, feat_df.values))

print("Result:", model.predict(final)[0])
