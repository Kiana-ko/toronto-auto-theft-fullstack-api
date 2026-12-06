# Toronto Auto Theft: Time of Day Predictor

A FastAPI app that loads a pickled scikit-learn model and predicts the time band of a reported auto theft in Toronto: Night (0 to 5), Morning (6 to 11), Afternoon (12 to 17) or Evening (18 to 23). It has a JSON API, a small Jinja front end with light and dark mode, and tests that run the model against rows it never trained on.

Built for COMP309 Data Warehousing, Group 1. This repo is the deployment part. The model and the analysis behind it were built by the whole group in the public repo [toronto-auto-theft-analysis](https://github.com/berlinernesse/toronto-auto-theft-analysis), and this app serves that model.

## The model

Decision Tree (`max_depth=None`, `min_samples_leaf=50`, `random_state=42`) trained on six features: `LOCATION_TYPE`, `PREMISES_TYPE`, `NEIGHBOURHOOD_158`, `DIVISION`, `OCC_DOW`, `OCC_YEAR`. It uses the same cleaning, features and 80/20 stratified split as the group's `TimeBand_Model.ipynb`.

| Score on 16,550 held-out rows | Value |
|---|---|
| Accuracy | 0.450 |
| Always guessing Evening | 0.440 |
| Macro F1 | 0.311 |

The model beats the baseline by only one point of accuracy, so the six features carry a weak signal. Macro F1 is the fairer score, since it gives the four bands equal weight.

## Data source

The model is trained on the **Auto Theft Open Data** file from the Toronto Police Service Public Safety Data Portal. It is open data, so anyone can download it for free. The raw file used here is `Auto_Theft_Open_Data_4481082360476864088(1).csv` (about 28 MB) and it is not stored in this repo.

To get it, go to the Toronto Police Service [Data & Maps](https://www.tps.ca/data-maps/) page, open the Public Safety Data Portal, find Auto Theft, and use the Download tab to export the spreadsheet as a CSV.

Reference: Toronto Police Service. *Auto Theft Open Data*. Public Safety Data Portal. https://www.tps.ca/data-maps/ (accessed 6 December 2026).

Toronto Police note that the data supplied by reporting parties is preliminary and may not be fully verified, so the scores here describe this file and not an official count of thefts.

## Files

| File | Job |
|---|---|
| `main.py` | FastAPI app. Loads the pickle once at startup, serves the pages and the JSON endpoints. |
| `train_and_pickle.py` | Rebuilds the model from the police CSV, prints the test scores, writes the pickle and saves the held-out rows. |
| `model/time_band_decision_tree.pkl` | The pickled bundle: pipeline, band order, feature names, dropdown options, test scores, scikit-learn version. |
| `templates/` | Jinja pages: `base.html` (layout, theme toggle), `index.html` (form), `result.html`, `model.html`, `status.html`. |
| `test_data/test_rows.csv` | Held-out rows with the true time band. Never used for training. |
| `test_client.py` | FastAPI test client. Sends all held-out rows through the API and prints accuracy and macro F1. |
| `test_main.http` | PyCharm HTTP Client requests with assertions. Needs the server running. |
| `requirements.txt` | Pinned library versions. |

## Pages and endpoints

| Method | Path | Use |
|---|---|---|
| GET | `/` | Form to describe a theft |
| POST | `/predict-form` | Form submit, shows the result page |
| GET | `/model` | Model info page: settings, scores, features |
| GET | `/status` | Health page with a live call to `/health` |
| POST | `/predict` | JSON in, JSON out, one theft |
| POST | `/predict-batch` | JSON list in, up to 2000 thefts (413 above that) |
| GET | `/health` | `{"status": "ok", "model_loaded": true}` |
| GET | `/model-info` | Model details as JSON |
| GET | `/docs` | FastAPI interactive docs |

Example body for `/predict`:

```json
{
  "LOCATION_TYPE": "Single Home, House (Attach Garage, Cottage, Mobile)",
  "PREMISES_TYPE": "House",
  "NEIGHBOURHOOD_158": "Milliken (130)",
  "DIVISION": "D42",
  "OCC_DOW": "Wednesday",
  "OCC_YEAR": 2026
}
```

Any field can be `null` or an empty string. The pipeline fills it with the most common training value (the median for the year), exactly as in training. A value the model never saw, such as `DIVISION` set to `D99`, returns a 422 error.

## Run it

Needs Python 3.9 or newer. The pinned versions are the ones that still support Python 3.9, so nothing newer is required.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app
```

Then open http://127.0.0.1:8000. The `.venv` folder keeps every library inside the project, so nothing is installed globally.

## Test it

With the virtual environment active:

```
python test_client.py
```

It needs no running server. Expected: health ok, one prediction, a 422 for `D99`, batch accuracy 0.450 and macro F1 0.311 on 16,550 held-out rows, and 200 responses for the form, model and status pages.

For the PyCharm HTTP Client, start the server, open `test_main.http` and run all requests. Every assertion turns green.

## Retrain the model

The raw police data is not in this repo (about 28 MB). Get the CSV as described under Data source, then pass its path:

```
python train_and_pickle.py "path/to/Auto_Theft_Open_Data.csv"
```

It prints the test scores, rewrites the pickle, reloads it to check the round trip and saves fresh held-out rows. The pickle only loads cleanly with the scikit-learn version that built it, which is why the versions are pinned and the bundle stores its own version. If the versions differ, `main.py` prints a warning at startup.

## Notes

- Pickle can run code when loaded. The app only loads its own file from `model/`. Never load a pickle from someone else.
- Years from 2000 to 2100 are accepted. Years outside what the model saw are treated like the nearest year it knows.

## Variable names

| Name | Meaning |
|---|---|
| `vault` | Dictionary holding the unpickled bundle while the app runs |
| `wake_the_oracle` | Startup hook that loads the pickle |
| `TheftSighting` | Pydantic model for one theft's six feature values |
| `check_the_sighting` | Rejects unseen categories and out of range years |
| `read_the_omens` | Builds the DataFrame, runs predict and predict_proba, returns plain Python types |
| `model_card` | Gathers the model facts for `/model-info` and the model page |
| `forge_oracle` | Builds the untrained pipeline |
| `load_the_loot` | Reads and cleans the CSV |
