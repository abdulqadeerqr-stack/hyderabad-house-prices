# Hyderabad house price prediction

Predicts the price of a flat in Hyderabad from its area, bedrooms, location and amenities.

**On 456 listings the model had not seen: R² 0.81, RMSE ₹37.7 lakh, MAE ₹20.5 lakh. Half of the predictions were within 15% of the listed price.**

![Median price per square foot by area, and predicted against actual prices](images/results.png)

## How it was tested

The raw file has 2,518 rows, but 520 are exact repeats. If they stay in, the same flat can be in both the training and test data and the score looks better than it is. I removed them, along with 84 rows whose amenities are unknown, which leaves 1,914 listings.

Listings with the same location and amenities are often from the same project, so each such group is kept on one side of the split.

Models were compared with 5-fold cross-validation on the training data only:

| Model | R² | RMSE (₹ lakh) |
|---|---|---|
| Always guess the median | -0.07 | 94.8 |
| Ridge regression | 0.77 | 43.9 |
| Random forest | 0.77 | 44.9 |

The random forest was chosen on R², but it is effectively tied with ridge regression. It was then scored once on the test set.

## Run it

```bash
pip install -r requirements.txt
python model.py
python predict.py --area 1500 --bedrooms 3 --location Kondapur --amenities LiftAvailable CarParking
pytest
```

The last command before the tests prints `Estimated price: Rs 65.8 lakh`.

## Limits

- These are asking prices from an older set of listings, so the estimates are not current market values.
- RMSE is much larger than the median error because a few luxury homes are hard to predict, and the model prices most of them too low.
- The data has no floor, age or exact address, which all affect price.

## Data

`data/hyderabad.csv` is the Hyderabad file from [Housing Prices in Metropolitan Areas of India](https://www.kaggle.com/datasets/ruchi798/housing-prices-in-metropolitan-areas-of-india) on Kaggle. The MIT license here covers the code, not the data.
