"""Predict Hyderabad house prices from area, bedrooms, location and amenities."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import TransformedTargetRegressor, make_column_transformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

HERE = Path(__file__).parent
NOT_AMENITIES = ["Price", "Area", "Location", "No. of Bedrooms", "Resale"]


def load(path=HERE / "data" / "hyderabad.csv"):
    """Drop repeated listings and rows where the amenities are unknown (coded as 9)."""
    df = pd.read_csv(path).drop_duplicates()
    amenities = df.columns.difference(NOT_AMENITIES)
    return df[(df[amenities] != 9).all(axis=1)].reset_index(drop=True)


def project_groups(df):
    """Listings that share a location and amenities are often from the same project, so keep them together."""
    amenities = df.columns.difference(NOT_AMENITIES)
    return df["Location"] + df[amenities].astype(str).agg("".join, axis=1)


def build(regressor):
    features = make_column_transformer(
        (make_pipeline(FunctionTransformer(np.log), StandardScaler()), ["Area", "No. of Bedrooms"]),
        (OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10), ["Location"]),
        remainder="passthrough",
    )
    # Prices are skewed, so the model learns log(price) and converts back.
    return TransformedTargetRegressor(make_pipeline(features, regressor), func=np.log, inverse_func=np.exp)


def candidates():
    return {
        "Always guess the median": build(DummyRegressor(strategy="median")),
        "Ridge regression": build(Ridge(alpha=1.0)),
        "Random forest": build(RandomForestRegressor(300, min_samples_leaf=2, max_features=0.4, random_state=42)),
    }


def compare(models, X, y, groups):
    folds = GroupKFold(5, shuffle=True, random_state=42)
    return pd.DataFrame([
        {"Model": name,
         "R2": cross_val_score(model, X, y, groups=groups, cv=folds).mean(),
         "RMSE (lakh)": -cross_val_score(
             model, X, y, groups=groups, cv=folds, scoring="neg_root_mean_squared_error").mean() / 1e5}
        for name, model in models.items()
    ]).set_index("Model")


def score(actual, predicted):
    return {
        "R2": r2_score(actual, predicted),
        "RMSE (lakh)": root_mean_squared_error(actual, predicted) / 1e5,
        "MAE (lakh)": mean_absolute_error(actual, predicted) / 1e5,
        "Median error %": 100 * np.median(np.abs(predicted / actual - 1)),
    }


def plot(df, actual, predicted):
    sns.set_theme(style="whitegrid", rc={"axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    top = df["Location"].value_counts().index[:10]
    rate = (df["Price"] / df["Area"])[df["Location"].isin(top)].groupby(df["Location"]).median().sort_values()
    axes[0].barh(rate.index, rate, color="#257de0", height=0.6)
    axes[0].set(title="Median price per sq ft, ten most listed areas", xlabel="Rupees per sq ft")
    axes[0].grid(axis="y", visible=False)
    axes[1].scatter(actual / 1e5, predicted / 1e5, s=18, alpha=0.5, color="#257de0")
    limits = [15, 1800]
    axes[1].plot(limits, limits, color="#666666", linewidth=1)
    axes[1].set(xscale="log", yscale="log", xlim=limits, ylim=limits, title="Test set: predicted against actual price",
                xlabel="Actual price (lakh, log scale)", ylabel="Predicted price (lakh, log scale)")
    fig.tight_layout()
    fig.savefig(HERE / "images" / "results.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    df = load()
    X, y, groups = df.drop(columns="Price"), df["Price"], project_groups(df)
    print(f"{len(df):,} listings in {groups.nunique():,} project groups after cleaning")

    # Keep each group on one side of the split, so near-identical flats cannot leak into the test.
    train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(X, y, groups))
    models = candidates()
    results = compare(models, X.iloc[train], y.iloc[train], groups.iloc[train])
    print("\n5-fold cross-validation on the training set\n", results.round(2).to_string())

    best = results["R2"].idxmax()
    model = models[best].fit(X.iloc[train], y.iloc[train])
    predicted = model.predict(X.iloc[test])
    print(f"\nTest set ({len(test)} listings), {best}")
    print(pd.Series(score(y.iloc[test], predicted)).round(2).to_string())

    plot(df, y.iloc[test], predicted)
    joblib.dump(model, HERE / "model.joblib")
