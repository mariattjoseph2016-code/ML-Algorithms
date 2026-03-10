import pandas as pd
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("data/house_prices_dataset_lr.csv")

# Ensure correct data types
df["Expensive"] = df["Expensive"].astype(int)

# Prepare data
features = ["SquareFootage", "Bedrooms", "Bathrooms"]
X = df[features]
y = df["Expensive"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling (optional but good for LR convergence)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# Predict on test set
y_pred = model.predict(X_test_scaled)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Logistic Regression Model Accuracy: {accuracy:.4f}")

# Save the model
model_data = {"model": model, "features": features, "scaler": scaler}
with open("lr_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

print("Logistic Regression model saved as lr_model.pkl")
