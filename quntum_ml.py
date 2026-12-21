
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score

from sklearn.svm import SVR


# Load dataset
data = pd.read_csv("soil_data.csv")

# Select features and target
X = data[["temperature", "rainfall", "soil_ph", "moisture"]]
y = data["organic_carbon"]


# Normalize input data
scaler = MinMaxScaler()
X = scaler.fit_transform(X)


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Quantum-inspired ML baseline using SVR
model = SVR(kernel="rbf", C=10, gamma="scale")

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)


# Evaluate model
print("QUANTUM-INSPIRED ML RESULTS")

print("Mean Absolute Error:",
      mean_absolute_error(y_test, predictions))

print("R2 Score:",
      r2_score(y_test, predictions))


# Sample prediction
sample = np.array([[28, 750, 6.5, 35]])

sample = scaler.transform(sample)

result = model.predict(sample)

print("\nPredicted Soil Organic Carbon:", result[0])
