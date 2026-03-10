import pandas as pd
import pickle
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("data/house_prices_dataset_svm.csv")

# Ensure correct data types
df["PriceCategory"] = df["PriceCategory"].astype(int)

# Prepare data
X = df[["SquareFootage", "Bedrooms", "Bathrooms"]]
y = df["PriceCategory"]

# Train-test split with stratification
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train SVM model
model = SVC(kernel='linear', random_state=42)
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"SVM Model Accuracy: {accuracy:.4f}")

# Save both the scaler and model
with open("svm_model.pkl", "wb") as f:
    pickle.dump((scaler, model), f)

print("SVM model saved as svm_model.pkl")
