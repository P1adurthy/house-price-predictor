# House price predictor
# Predict the price of a house from its size, bedrooms and age
# using plain linear regression.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# small practice dataset I put together (prices are made up, in $1000s)
data = pd.read_csv("houses.csv")
print("Number of houses:", len(data))
print(data.head(), "\n")

X = data[["size_sqft", "bedrooms", "age_years"]]
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=1
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
error = mean_absolute_error(y_test, predictions)
print("On average the model is off by about $", round(error, 1), "k")

# what did the model learn?
for name, value in zip(X.columns, model.coef_):
    print(f"  each extra unit of {name} changes the price by {value:.2f}k")

# predict a new house: 1500 sqft, 3 bedrooms, 10 years old
new_house = pd.DataFrame([[1500, 3, 10]], columns=X.columns)
print("\nPredicted price for my example house: $", round(model.predict(new_house)[0], 1), "k")
