import joblib
import pandas as pd

# Load trained model
model = joblib.load("outputs/models/customer_model.joblib")

# Get customer details
income = float(input("Enter Annual Income (k$): "))
score = float(input("Enter Spending Score (1-100): "))

# Create input data
data = pd.DataFrame({
    "Annual Income (k$)": [income],
    "Spending Score (1-100)": [score]
})

# Predict customer group
result = model.predict(data)

print("\nCustomer belongs to Cluster:", result[0])