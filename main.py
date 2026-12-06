import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ValidationError, field_validator

HERE = Path(__file__).resolve().parent
VAULT_FILE = HERE / "model" / "time_band_decision_tree.pkl"
BATCH_LIMIT = 2000
templates = Jinja2Templates(directory=str(HERE / "templates"))
vault = {}


@asynccontextmanager
async def wake_the_oracle(app: FastAPI):
    # wake_the_oracle responsible for loading the model using pickle via lifespan to do load it once at startup
    with open(VAULT_FILE, "rb") as scroll:
        vault.update(pickle.load(scroll))
    if vault["sklearn_version"] != sklearn.__version__:
        print(f"WARNING: pickle built with scikit-learn {vault['sklearn_version']}, running {sklearn.__version__}. Rerun train_and_pickle.py.")
    yield
    vault.clear()


app = FastAPI(title="Toronto Auto Theft Time Band API", lifespan=wake_the_oracle)


class TheftSighting(BaseModel):
    LOCATION_TYPE: Optional[str] = None
    PREMISES_TYPE: Optional[str] = None
    NEIGHBOURHOOD_158: Optional[str] = None
    DIVISION: Optional[str] = None
    OCC_DOW: Optional[str] = None
    OCC_YEAR: Optional[int] = None

    @field_validator("*", mode="before")
    @classmethod
    def blank_means_unknown(cls, value):
        if isinstance(value, str) and value.strip() == "":
            return None
        return value.strip() if isinstance(value, str) else value


def check_the_sighting(sighting: TheftSighting):
    for feature in vault["category_features"]:
        value = getattr(sighting, feature)
        if value is not None and value not in vault["options"][feature]:
            raise HTTPException(status_code=422, detail=f"{feature}: '{value}' is not a value the model was trained on")
    low, high = 2000, 2100
    if sighting.OCC_YEAR is not None and not low <= sighting.OCC_YEAR <= high:
        raise HTTPException(status_code=422, detail=f"OCC_YEAR must be between {low} and {high}")


def read_the_omens(sightings: list[TheftSighting]) -> list[dict]:
    # For turning sightings into predictions using the pipeline via a DataFrame to do return plain Python types
    for sighting in sightings:
        check_the_sighting(sighting)
    frame = pd.DataFrame([s.model_dump() for s in sightings], columns=vault["features"])
    for feature in vault["category_features"]:
        frame[feature] = frame[feature].astype(object).where(frame[feature].notna(), np.nan)
    pipeline = vault["pipeline"]
    guesses = pipeline.predict(frame)
    chances = pipeline.predict_proba(frame)
    classes = list(pipeline.named_steps["model"].classes_)
    omens = []
    for guess, row in zip(guesses, chances):
        by_band = {band: round(float(row[classes.index(band)]), 4) for band in vault["band_order"]}
        omens.append({"time_band": str(guess), "probabilities": by_band})
    return omens


def page_context(request: Request, **extra):
    return {
        "request": request,
        "options": vault["options"],
        "year_span": vault["year_span"],
        "scores": vault["test_scores"],
        "model_name": vault["model_name"],
        "bands": vault["band_order"],
        **extra,
    }


@app.get("/", response_class=HTMLResponse)
async def show_the_form(request: Request):
    return templates.TemplateResponse(request, "index.html", page_context(request, result=None, error=None, picked={}))


@app.post("/predict-form", response_class=HTMLResponse)
async def answer_the_form(request: Request):
    raw = dict((await request.form()).items())
    picked = {key: raw.get(key, "") for key in vault["features"]}
    try:
        sighting = TheftSighting(**picked)
        result = read_the_omens([sighting])[0]
        error = None
    except ValidationError as problem:
        result, error = None, "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in problem.errors())
    except HTTPException as problem:
        result, error = None, problem.detail
    next_page = "result.html" if result else "index.html"
    return templates.TemplateResponse(request, next_page, page_context(request, result=result, error=error, picked=picked))


@app.post("/predict")
async def predict_one(sighting: TheftSighting):
    return read_the_omens([sighting])[0]


@app.post("/predict-batch")
async def predict_many(sightings: list[TheftSighting]):
    if len(sightings) > BATCH_LIMIT:
        raise HTTPException(status_code=413, detail=f"Send at most {BATCH_LIMIT} rows at a time")
    return {"count": len(sightings), "predictions": read_the_omens(sightings)}


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": bool(vault)}


def model_card() -> dict:
    return {
        "model": vault["model_name"],
        "settings": vault["settings"],
        "target": "time_band",
        "bands": vault["band_order"],
        "features": vault["features"],
        "training_rows": vault["training_rows"],
        "test_scores": vault["test_scores"],
        "year_span": vault["year_span"],
        "scikit_learn": vault["sklearn_version"],
        "category_options": vault["options"],
    }


@app.get("/model-info")
async def model_info():
    return model_card()


@app.get("/model", response_class=HTMLResponse)
async def show_the_model(request: Request):
    return templates.TemplateResponse(request, "model.html", page_context(request, card=model_card()))


@app.get("/status", response_class=HTMLResponse)
async def show_the_pulse(request: Request):
    pulse = {"loaded": bool(vault), "built_with": vault["sklearn_version"], "running": sklearn.__version__}
    return templates.TemplateResponse(request, "status.html", page_context(request, pulse=pulse))