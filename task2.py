import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("Support Ticket Classification Project")
print("Libraries imported successfully!")
X_train = pd.read_csv("X_train.csv")
y_train = pd.read_csv("y_train.csv")

print("X_train columns:", X_train.columns.tolist())
print("y_train columns:", y_train.columns.tolist())
X_test = pd.read_csv("X_test.csv")
y_test = pd.read_csv("y_test.csv")

print("Test data loaded successfully!")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
X_train_text = X_train["text"].fillna("")
X_test_text = X_test["text"].fillna("")

y_train_labels = y_train["category_truth"]
y_test_labels = y_test["category_truth"]

vectorizer = TfidfVectorizer(stop_words="english")

X_train_tfidf = vectorizer.fit_transform(X_train_text)
X_test_tfidf = vectorizer.transform(X_test_text)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train_labels)

predictions = model.predict(X_test_tfidf)

print("Model training completed!")
print("Accuracy:", accuracy_score(y_test_labels, predictions))
print(classification_report(y_test_labels, predictions))
import joblib

joblib.dump(model, "ticket_category_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model saved successfully!")
new_ticket = ["My internet connection is not working"]

new_ticket_tfidf = vectorizer.transform(new_ticket)

predicted_category = model.predict(new_ticket_tfidf)

print("New Ticket:", new_ticket[0])
print("Predicted Category:", predicted_category[0])
def predict_priority(ticket):
    ticket = ticket.lower()

    if any(word in ticket for word in ["urgent", "critical", "not working", "unable", "security"]):
        return "High"
    elif any(word in ticket for word in ["slow", "delay", "error", "problem"]):
        return "Medium"
    else:
        return "Low"

priority = predict_priority(new_ticket[0])
print("Predicted Priority:", priority)