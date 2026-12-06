import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

BAND_ORDER = ["Night", "Morning", "Afternoon", "Evening"]
WEEK_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CATEGORY_FEATURES = ["LOCATION_TYPE", "PREMISES_TYPE", "NEIGHBOURHOOD_158", "DIVISION", "OCC_DOW"]
NUMBER_FEATURES = ["OCC_YEAR"]
LOOKOUT_FEATURES = CATEGORY_FEATURES + NUMBER_FEATURES
TREE_SETTINGS = {"max_depth": None, "min_samples_leaf": 50, "random_state": 42}

HERE = Path(__file__).resolve().parent
LOOT_CSV = HERE.parent / "toronto-auto-theft-analysis" / "datasets" / "Auto_Theft_Open_Data_4481082360476864088(1).csv"
VAULT_FILE = HERE / "model" / "time_band_decision_tree.pkl"
TEST_ROWS_FILE = HERE / "test_data" / "test_rows.csv"


def load_the_loot(csv_path):
    # for reading the police data using pandas via the same cleaning rules as TimeBand_Model.ipynb to do rebuild identical features and labels
    loot = pd.read_csv(csv_path, low_memory=False)
    loot["OCC_DOW"] = loot["OCC_DOW"].str.strip()
    for column in ["DIVISION", "NEIGHBOURHOOD_158"]:
        loot[column] = loot[column].replace("NSA", np.nan)
    loot["time_band"] = pd.cut(loot["OCC_HOUR"], bins=[-1, 5, 11, 17, 23], labels=BAND_ORDER).astype(str)
    return loot


def forge_oracle():
    category_steps = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    year_steps = Pipeline([("fill", SimpleImputer(strategy="median"))])
    prep = ColumnTransformer([
        ("categories", category_steps, CATEGORY_FEATURES),
        ("year", year_steps, NUMBER_FEATURES),
    ])
    return Pipeline([("prep", prep), ("model", DecisionTreeClassifier(**TREE_SETTINGS))])


def list_the_options(loot):
    options = {}
    for feature in CATEGORY_FEATURES:
        seen = loot[feature].dropna().unique().tolist()
        options[feature] = [d for d in WEEK_ORDER if d in seen] if feature == "OCC_DOW" else sorted(seen)
    return options


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else LOOT_CSV
    if not csv_path.exists():
        sys.exit(f"CSV not found at {csv_path}\nClone toronto-auto-theft-analysis next to this folder, or pass the CSV path: python train_and_pickle.py <path to csv>")
    loot = load_the_loot(csv_path)
    lookout = loot[LOOKOUT_FEATURES]
    verdicts = loot["time_band"]

    row_ids = np.arange(len(loot))
    ids_train, ids_test = train_test_split(row_ids, test_size=0.2, random_state=42, stratify=verdicts)
    print(f"Training rows: {len(ids_train):,}  Testing rows: {len(ids_test):,}")

    oracle = forge_oracle().fit(lookout.iloc[ids_train], verdicts.iloc[ids_train])
    guesses = oracle.predict(lookout.iloc[ids_test])
    test_accuracy = accuracy_score(verdicts.iloc[ids_test], guesses)
    test_macro_f1 = f1_score(verdicts.iloc[ids_test], guesses, labels=BAND_ORDER, average="macro", zero_division=0)
    always_evening = (verdicts.iloc[ids_test] == "Evening").mean()
    print(f"Test accuracy: {test_accuracy:.3f}  (always-Evening baseline: {always_evening:.3f})")
    print(f"Test macro F1: {test_macro_f1:.3f}")

    shares = verdicts.iloc[ids_train].value_counts(normalize=True)
    bundle = {
        "pipeline": oracle,
        "model_name": "Decision Tree",
        "settings": TREE_SETTINGS,
        "features": LOOKOUT_FEATURES,
        "category_features": CATEGORY_FEATURES,
        "band_order": BAND_ORDER,
        "band_shares": {band: round(float(shares.get(band, 0.0)), 4) for band in BAND_ORDER},
        "options": list_the_options(loot),
        "year_span": (int(loot["OCC_YEAR"].min()), int(loot["OCC_YEAR"].max())),
        "training_rows": int(len(ids_train)),
        "test_scores": {
            "accuracy": round(float(test_accuracy), 3),
            "macro_f1": round(float(test_macro_f1), 3),
            "always_evening_accuracy": round(float(always_evening), 3),
            "test_rows": int(len(ids_test)),
        },
        "sklearn_version": sklearn.__version__,
    }

    VAULT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(VAULT_FILE, "wb") as vault:
        pickle.dump(bundle, vault)

    with open(VAULT_FILE, "rb") as vault:
        revived = pickle.load(vault)
    sample = lookout.iloc[ids_test[:200]]
    same = np.array_equal(revived["pipeline"].predict(sample), oracle.predict(sample))
    print(f"Pickle round trip matches the original model: {same}")

    TEST_ROWS_FILE.parent.mkdir(parents=True, exist_ok=True)
    test_rows = lookout.iloc[ids_test].assign(actual_time_band=verdicts.iloc[ids_test].to_numpy())
    test_rows["OCC_YEAR"] = test_rows["OCC_YEAR"].astype("Int64")
    test_rows.to_csv(TEST_ROWS_FILE, index=False)
    print(f"Saved {VAULT_FILE.name} and {len(test_rows):,} held-out test rows")


if __name__ == "__main__":
    main()