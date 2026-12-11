import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.read_csv("houses.csv")

X = data[["size_sqft", "bedrooms", "age_years"]]
y = data["price"]

model = LinearRegression()
model.fit(X, y)

# a 1500 sqft house with 3 bedrooms that is 10 years old
my_house = pd.DataFrame([[1500, 3, 10]], columns=X.columns)
print("predicted price: $", round(model.predict(my_house)[0]), "k")
