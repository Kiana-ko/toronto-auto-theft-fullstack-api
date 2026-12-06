from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import accuracy_score, f1_score

from main import app

HERE = Path(__file__).resolve().parent
TEST_ROWS_FILE = HERE / "test_data" / "test_rows.csv"
BAND_ORDER = ["Night", "Morning", "Afternoon", "Evening"]
FEATURES = ["LOCATION_TYPE", "PREMISES_TYPE", "NEIGHBOURHOOD_158", "DIVISION", "OCC_DOW", "OCC_YEAR"]
CHUNK = 1000


def rows_as_json(frame):
    # rows_as_json responsible for turning blanks into JSON null using pandas via object casting to do avoid NaN breaking the request
    cleaned = frame[FEATURES].astype(object).where(frame[FEATURES].notna(), None)
    return cleaned.to_dict(orient="records")


def main():
    held_out = pd.read_csv(TEST_ROWS_FILE)
    print(f"Loaded {len(held_out):,} held-out rows that were never used for training")

    with TestClient(app) as client:
        print("GET /health ->", client.get("/health").json())

        first = rows_as_json(held_out.head(1))[0]
        single = client.post("/predict", json=first)
        print("POST /predict ->", single.status_code, single.json(), "| actual:", held_out.loc[0, "actual_time_band"])

        bad = client.post("/predict", json={**first, "DIVISION": "D99"})
        print("POST /predict with DIVISION D99 ->", bad.status_code, bad.json())

        guesses = []
        for start in range(0, len(held_out), CHUNK):
            chunk = held_out.iloc[start:start + CHUNK]
            reply = client.post("/predict-batch", json=rows_as_json(chunk))
            reply.raise_for_status()
            guesses.extend(item["time_band"] for item in reply.json()["predictions"])

        actual = held_out["actual_time_band"]
        print(f"Batch accuracy on held-out rows: {accuracy_score(actual, guesses):.3f}")
        print(f"Batch macro F1 on held-out rows: {f1_score(actual, guesses, labels=BAND_ORDER, average='macro', zero_division=0):.3f}")
        print(f"Always-Evening baseline accuracy: {(actual == 'Evening').mean():.3f}")

        page = client.get("/")
        print("GET / (HTML form) ->", page.status_code, "| has form:", "<form" in page.text)
        posted = client.post("/predict-form", data={**{k: ("" if v is None else v) for k, v in first.items()}})
        print("POST /predict-form ->", posted.status_code, "| shows a verdict:", 'class="verdict"' in posted.text)

        model_page = client.get("/model")
        print("GET /model (HTML page) ->", model_page.status_code, "| shows the model card:", "Model card" in model_page.text)
        status_page = client.get("/status")
        print("GET /status (HTML page) ->", status_page.status_code, "| shows the live check:", "Live check" in status_page.text)


if __name__ == "__main__":
    main()
