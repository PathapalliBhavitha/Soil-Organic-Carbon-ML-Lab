
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv("data.csv")

# Display dataset
print("Soil Carbon Dataset:")
print(data.head())

# Select input and output columns
X = data[[
    "pH",
    "Nitrogen",
    "Phosphorus",
    "Potassium",
    "Moisture",
    "Temperature"
]]

y = data["Organic_Carbon"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Machine Learning Model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
accuracy = r2_score(y_test, predictions)

print("\nModel Results")
print("Mean Absolute Error:", mae)
print("R2 Score:", accuracy)

# Predict soil organic carbon
new_soil = pd.DataFrame([{
    "pH": 6.5,
    "Nitrogen": 45,
    "Phosphorus": 30,
    "Potassium": 40,
    "Moisture": 25,
    "Temperature": 28
}])

result = model.predict(new_soil)

print("\nPredicted Soil Organic Carbon:", result[0])

# Plot actual vs predicted values
plt.scatter(y_test, predictions)
plt.xlabel("Actual Organic Carbon")
plt.ylabel("Predicted Organic Carbon")
plt.title("Soil Organic Carbon Prediction")
plt.show()
