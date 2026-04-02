import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.read_csv("student_data.csv")

X = data[["study_hours"]]
y = data["score"]

model = LinearRegression()
model.fit(X, y)

print("Prediction for 5 hours study:", model.predict([[5]]))
