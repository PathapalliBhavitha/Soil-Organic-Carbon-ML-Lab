
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# Load dataset
data = pd.read_csv("soil_data.csv")

# Input features and target
X = data[["temperature", "rainfall", "soil_ph", "moisture"]]
y = data["organic_carbon"]


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Linear Regression Model
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)


# Random Forest Model
forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

forest_model.fit(X_train, y_train)

forest_predictions = forest_model.predict(X_test)


# Evaluate models
print("CLASSICAL MACHINE LEARNING RESULTS")

print("\nLinear Regression")
print("MAE:", mean_absolute_error(y_test, linear_predictions))
print("R2 Score:", r2_score(y_test, linear_predictions))


print("\nRandom Forest")
print("MAE:", mean_absolute_error(y_test, forest_predictions))
print("R2 Score:", r2_score(y_test, forest_predictions))


# Compare models
print("\nMODEL COMPARISON")

if r2_score(y_test, linear_predictions) > r2_score(y_test, forest_predictions):
    print("Linear Regression performs better.")
else:
    print("Random Forest performs better.")
