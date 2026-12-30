"""Train a baseline and a tuned CatBoost model for paddy yield."""
import itertools
import json

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = "data/paddy.csv"
CAT = ["district", "season"]
FEATURES = CAT + ["year", "sown_area_ha", "prev_yield", "avg_prev3_yield"]
TARGET = "yield_kg_per_ha"


def load_and_clean():
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip().str.lower()
    for col in CAT:
        df[col] = df[col].str.strip().str.title()
    for col in ["year", "sown_area_ha", TARGET]:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")
    df = df.dropna(subset=CAT + ["year", "sown_area_ha", TARGET]).drop_duplicates(["district", "season", "year"])
    df = df[(df[TARGET] > 0) & (df["sown_area_ha"] > 0)]
    df = df.astype({"year": int}).sort_values("year")

    # Past yields of the same district and season (shifted, so no leakage)
    past = df.groupby(CAT)[TARGET]
    df["prev_yield"] = past.shift(1)
    df["avg_prev3_yield"] = past.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    return df.dropna(subset=["prev_yield"])


def make_catboost(params):
    return CatBoostRegressor(**params, cat_features=CAT, loss_function="RMSE",
                             random_seed=42, verbose=0, allow_writing_files=False)


def tune(train):
    """Grid search, validating on each of the last 3 training years in turn."""
    years = sorted(train["year"].unique())[-3:]
    best_score, best_params = float("inf"), None
    for depth, lr, iters in itertools.product([4, 6, 8], [0.03, 0.1], [300, 600]):
        params = {"depth": depth, "learning_rate": lr, "iterations": iters}
        scores = []
        for y in years:
            past, val = train[train["year"] < y], train[train["year"] == y]
            model = make_catboost(params).fit(past[FEATURES], past[TARGET])
            scores.append(np.sqrt(mean_squared_error(val[TARGET], model.predict(val[FEATURES]))))
        if np.mean(scores) < best_score:
            best_score, best_params = np.mean(scores), params
    return best_params


def evaluate(model, test):
    pred = model.predict(test[FEATURES])
    return {"MAE": float(mean_absolute_error(test[TARGET], pred)),
            "RMSE": float(np.sqrt(mean_squared_error(test[TARGET], pred))),
            "R2": float(r2_score(test[TARGET], pred))}


if __name__ == "__main__":
    df = load_and_clean()
    cutoff = sorted(df["year"].unique())[-3]  # last 3 years are the test set
    train, test = df[df["year"] < cutoff], df[df["year"] >= cutoff]

    baseline = make_pipeline(
        ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT)],
                          remainder="passthrough"),
        LinearRegression()).fit(train[FEATURES], train[TARGET])

    params = tune(train)
    model = make_catboost(params).fit(train[FEATURES], train[TARGET])

    results = {"rows": len(df), "best_params": params,
               "baseline": evaluate(baseline, test), "catboost": evaluate(model, test)}
    print(json.dumps(results, indent=2))
    with open("metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    joblib.dump({"model": model, "districts": sorted(df["district"].unique()),
                 "last_year": int(df["year"].max()),
                 "history": df[CAT + ["year", TARGET]]}, "model.joblib")

    # Error for each test year, to see where the models struggle
    for y, group in test.groupby("year"):
        print(y, "baseline RMSE", round(evaluate(baseline, group)["RMSE"]),
              "| CatBoost RMSE", round(evaluate(model, group)["RMSE"]),
              "| mean yield", round(group[TARGET].mean()))
