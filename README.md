# House Price Predictor 🏠

A simple regression project: give it the size, number of bedrooms and age of a house,
and it guesses the price.

I used a small practice dataset (30 houses, prices made up) so the whole thing
is easy to follow from start to finish.

## What it does

- Reads `houses.csv` with pandas
- Trains a Linear Regression model with scikit-learn
- Shows how far off the predictions are on average (mean absolute error)
- Prints what the model learned about each feature
- Predicts the price of a new example house

## How to run it

```bash
pip install -r requirements.txt
python predict.py
```

## What I learned

- Linear regression is basically fitting the best straight line through the data
- The coefficients tell you a story: bigger houses cost more, older houses cost less
- Mean absolute error is an easy way to explain model accuracy to anyone

## Ideas for later

- Swap in a real dataset (like the Kaggle house prices one)
- Try a Random Forest and see if it beats linear regression
- Add a plot of predicted vs actual prices
