# Tumor Risk Predictor

An end-to-end machine learning project: a scikit-learn model trained on the Wisconsin Diagnostic Breast Cancer dataset, served through a **FastAPI** REST API with a built-in web UI, tested with **pytest**, containerized with **Docker**, and checked by **GitHub Actions** CI.

> Educational demo only. Not a medical device and not for diagnosis.

![Tumor risk predictor web UI showing a high-risk prediction](docs/demo-malignant.png)

## Features

- Compares three models (logistic regression, random forest, gradient boosting) with 5-fold stratified cross-validation and selects the best by ROC AUC
- Reports held-out test metrics and permutation feature importance
- `POST /predict` with strict input validation (Pydantic) and a risk level (low, moderate, high)
- Web UI at `/` with example loaders, live prediction, model metrics and top features
- Interactive API docs at `/docs`
- Automated tests for the API, validation and model sanity
- One-command Docker build that trains the model inside the image

## Results

Trained on 455 samples, evaluated on a stratified held-out set of 114 (10 mean cell-nucleus features).

| Model | 5-fold CV ROC AUC |
|---|---|
| Logistic regression | 0.985 |
| Random forest | 0.984 |
| **Gradient boosting (selected)** | **0.988** |

Held-out test: ROC AUC **0.979**, accuracy **0.947**, precision **0.950**, recall **0.905**, F1 **0.927**.

Numbers can shift slightly across library versions. Re-run `python -m src.train` and update this table with your own output.

## Tech stack

Python, scikit-learn, pandas, FastAPI, Uvicorn, Pydantic, pytest, Docker, GitHub Actions, vanilla HTML/CSS/JS

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m src.train                                  # creates models/
uvicorn src.app.main:app --reload
```

Open http://localhost:8000 for the UI or http://localhost:8000/docs for the API docs.

## Run with Docker

```bash
docker build -t tumor-risk-api .
docker run -p 8000:8000 tumor-risk-api
```

## API example

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "mean_radius": 20.5, "mean_texture": 21.5, "mean_perimeter": 135, "mean_area": 1300,
  "mean_smoothness": 0.1, "mean_compactness": 0.15, "mean_concavity": 0.18,
  "mean_concave_points": 0.1, "mean_symmetry": 0.19, "mean_fractal_dimension": 0.06
}'
```

```json
{"probability_malignant": 0.99, "label": "malignant", "risk_level": "high"}
```

## Project structure

```
src/train.py          training, model comparison, evaluation, artifacts
src/app/main.py       FastAPI app and endpoints
src/app/static/       web UI
tests/test_api.py     API and model tests
models/               generated model and metadata (model.joblib is git-ignored)
Dockerfile            builds the image and trains the model
.github/workflows/    CI: train and test on every push
```

## Testing

```bash
python -m src.train && pytest -q
```

## Limitations and future work

- Small dataset (569 samples) and only the 10 mean features; the 30-feature version could score higher
- No probability calibration or threshold tuning for recall-focused use
- Add SHAP explanations per prediction, a model registry, and deployment to Render or Hugging Face Spaces

## License

MIT
