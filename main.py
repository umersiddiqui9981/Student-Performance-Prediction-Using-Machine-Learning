import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("student_data.csv")

# Train model
X = data[["study_hours"]]
y = data["score"]

model = LinearRegression()
model.fit(X, y)

# Prediction
print("Prediction for 5 hours study:", model.predict([[5]]))


# --------- NEW PART (Grade Calculation) ---------

grades = ["B", "B", "B", "B", "B", "S"]

# Grade points
points = {"S": 10, "A": 9, "B": 7, "C": 6}

total = 0
for g in grades:
    total += points[g]

gpa = total / len(grades)

print("Your GPA is:", round(gpa, 2))
