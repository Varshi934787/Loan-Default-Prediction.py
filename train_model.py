import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# -------------------------------
# 1. Load Dataset
# -------------------------------
DATA_PATH = "data/loan.csv"   # <-- make sure dataset is here
df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# -------------------------------
# 2. Preprocessing
# -------------------------------
# Example: Drop rows with missing values (you can improve this)
df = df.dropna()

# Features & target
X = df.drop("Loan_Status", axis=1)   # <-- change target column name if different
y = df["Loan_Status"]

# -------------------------------
# 3. Train/Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# 4. Train Model
# -------------------------------
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# -------------------------------
# 5. Evaluate
# -------------------------------
y_pred = model.predict(X_test)
print("\n✅ Model Evaluation")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# -------------------------------
# 6. Save Model
# -------------------------------
os.makedirs("artifacts", exist_ok=True)
joblib.dump(model, "artifacts/model.pkl")
print("\nModel saved to artifacts/model.pkl")
