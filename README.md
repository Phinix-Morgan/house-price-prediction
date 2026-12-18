# House Price Prediction

**A machine-learning regression project that estimates residential property prices using five property characteristics and a trained Random Forest Regressor, served through Streamlit.**

The repository includes an exploratory training notebook, its Colab-exported Python script, a housing dataset, a serialized model, and an interactive application. It demonstrates the workflow from feature selection and model evaluation to serving predictions without retraining on every request.

This is a standalone Random Forest project, distinct from [House Price Predictor X](https://github.com/Phinix-Morgan/house-price-predictor-x).

## Features

- Interactive Streamlit interface with numeric property inputs and an estimated price result.
- Pretrained scikit-learn model bundled alongside the application.
- Reproducible 80/20 train/validation split with a fixed random seed.
- Baseline Random Forest and constrained-tree experiment with MAE, MSE and R² evaluation.

## Quick start

### Prerequisites

- Git.
- Python 3.11 recommended (the included development container uses Python 3.11).
- pip, virtual environment support and a modern browser.
- Internet access for installing dependencies. No external API, database, account, GPU or API key is required to run the app.

### Install

```bash
git clone https://github.com/Phinix-Morgan/house-price-prediction.git
cd house-price-prediction
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` instead of the `source` command.

The requirements file lists NumPy, pandas, scikit-learn and Streamlit without version pins. Pickle compatibility is version-dependent; if model loading fails or warns about an inconsistent scikit-learn version, either install versions matching the artifact's training environment or retrain with the installed environment. Do not load pickle files from untrusted sources.

### Run

From the repository root:

```bash
python -m streamlit run "MAIN APP/streamlit_app.py"
```

Open **http://localhost:8501**. The application resolves `house_price_model_kaggle.pkl` relative to the script, so leave both files in `MAIN APP/`. No training is needed for the bundled model.

## Using the application

Enter values for the five inputs, then click **Predict Price**. The application creates a one-row pandas DataFrame using the same feature names and order as training, calls the model's `predict()` method and displays the result with dollar formatting.

| Input | Model feature | Accepted UI range |
| --- | --- | --- |
| Square footage | `Square_Footage` | 500–5,000 sq ft |
| Bedrooms | `Num_Bedrooms` | 1–5 |
| Year built | `Year_Built` | 1900–2023 |
| Lot size | `Lot_Size` | 0.0–5.0 |
| Garage size | `Garage_Size` | 0–3 |

Lot and garage units are not explicitly documented in the dataset or UI; match the original dataset convention rather than converting units arbitrarily. Currency is displayed as dollars, but the dataset does not establish a specific real-estate market or valuation date.

Example inputs: 4,615 square feet, four bedrooms, year 2000, lot size 1.7 and garage size 1. Use the prediction shown by the running app rather than treating a fixed example output as a live estimate.

## Architecture

```mermaid
flowchart LR
    A[Housing CSV] --> B[Feature selection]
    B --> C[80/20 random split]
    C --> D[Random Forest training and evaluation]
    D --> E[Serialized model]
    F[Streamlit property form] --> G[Five-column DataFrame]
    E --> H[Model inference]
    G --> H
    H --> I[Estimated price]
```

| Component | Technology |
| --- | --- |
| Regression | scikit-learn RandomForestRegressor |
| Data handling | pandas, NumPy |
| Model serialization | Python pickle |
| User interface | Streamlit |
| Experimentation | Jupyter / Google Colab |

## Dataset and training

The included [housing dataset](DATASET/house_price_regression_dataset.csv) contains eight columns; the recorded notebook shows 1,000 rows with no missing values. The target is `House_Price`.

Five features are used by the shipped implementation: `Square_Footage`, `Num_Bedrooms`, `Year_Built`, `Lot_Size` and `Garage_Size`. `Num_Bathrooms` and `Neighborhood_Quality` are available in the CSV but not used by the current model.

The dataset's geographic coverage, collection provenance, measurement units for lot/garage size and representativeness are not fully established in the repository. Do not interpret this dataset as verified current-market pricing data.

### Recorded model evaluation

The notebook creates an 80% training / 20% validation split using `random_state=1`. It first evaluates a default Random Forest and then compares `max_leaf_nodes` values from 128 through 133, selecting the smallest validation MAE in that constrained search.

| Notebook experiment | MAE | MSE | R² |
| --- | ---: | ---: | ---: |
| Default Random Forest | 16,695.06 | 449,309,927.34 | 0.99252 |
| Constrained Random Forest (`max_leaf_nodes=133`) | 17,570.03 | 486,291,600.32 | 0.99191 |

Source: saved cell outputs in the [training notebook](JUPYTER%20FILE/house_prediction_kaggle.ipynb). These are recorded experimental results, not a fresh evaluation of the serialized artifact.

The default forest performs better on these recorded metrics; the constrained model is the best among the six constrained candidates, not an improvement over the baseline. The same validation split was used for selecting the constrained model and reporting results. Consequently, these scores are not an unbiased independent test of generalization. R² is a regression goodness-of-fit measure, not percentage prediction accuracy.

### Retrain using the original notebook

1. Open `JUPYTER FILE/house_prediction_kaggle.ipynb` in Google Colab, or adapt it to a local notebook environment.
2. Place `DATASET/house_price_regression_dataset.csv` in the notebook's current working directory (the notebook uses a relative filename).
3. Run the cells in order: load data, select features, split, fit baseline, evaluate the constrained candidates, fit the final estimator and export `house_price_model.pkl`.
4. Copy the exported pickle to `MAIN APP/house_price_model_kaggle.pkl` after backing up the existing model.
5. Restart the Streamlit process and run the same smoke test.

The notebook also imports TensorFlow (unused for the actual Random Forest) and tabulate. Its final export cell uses `google.colab.files.download`; the generated `PYTHON FILE/house_prediction_kaggle.py` is a Colab export, not a standalone local training command without adjustment.

### Local retraining alternative

The following recreates the notebook's constrained-model experiment using only the app's installed dependencies. Save it as a separate local script at the repository root and run it from that directory. It writes a new candidate artifact rather than overwriting the bundled model.

```python
import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

data = pd.read_csv("DATASET/house_price_regression_dataset.csv")
features = [
    "Square_Footage", "Num_Bedrooms", "Year_Built",
    "Lot_Size", "Garage_Size",
]
X_train, X_val, y_train, y_val = train_test_split(
    data[features], data["House_Price"], test_size=0.2, random_state=1
)

candidates = {}
for leaves in range(128, 134):
    model = RandomForestRegressor(max_leaf_nodes=leaves, random_state=1)
    model.fit(X_train, y_train)
    candidates[leaves] = mean_absolute_error(y_val, model.predict(X_val))

best_leaves = min(candidates, key=candidates.get)
model = RandomForestRegressor(max_leaf_nodes=best_leaves, random_state=1)
model.fit(X_train, y_train)
predictions = model.predict(X_val)

print("Selected leaf limit:", best_leaves)
print("MAE:", mean_absolute_error(y_val, predictions))
print("MSE:", mean_squared_error(y_val, predictions))
print("R²:", r2_score(y_val, predictions))

with Path("house_price_model_candidate.pkl").open("wb") as file:
    pickle.dump(model, file)
```

To use the candidate, back up the existing trusted pickle and rename/copy the new candidate to the application model filename. For a more rigorous experiment, tune on a validation set or with cross-validation, compare with the unrestricted baseline, and evaluate only once on an untouched test set.

## Project structure

```text
house-price-prediction/
├── DATASET/
│   └── house_price_regression_dataset.csv
├── JUPYTER FILE/
│   └── house_prediction_kaggle.ipynb
├── PYTHON FILE/
│   └── house_prediction_kaggle.py
├── MAIN APP/
│   ├── streamlit_app.py
│   └── house_price_model_kaggle.pkl
├── .devcontainer/
│   └── devcontainer.json
└── requirements.txt
```

## Verification and deployment

No automated tests or version-locked dependency file are currently provided. For a manual smoke test, launch the app, enter valid values, request a prediction and check that a finite price is displayed without model-loading or feature-shape errors. Repeat with different values.

The included development-container configuration targets Python 3.11 and forwards port 8501. For hosting, configure a Streamlit-supported environment with the repository's requirements and set `MAIN APP/streamlit_app.py` as the entry point. Ensure the model artifact is present in the deployment. Pin the tested Python/library versions for repeatability and do not disable Streamlit's security protections on a public deployment.

## Limitations

- The model is trained on a small dataset and only five features. It does not explicitly account for the property's location, market trends, bathrooms, condition or comparable sales.
- Recorded validation results do not establish accuracy for unseen regions, current markets or real estate transactions.
- The output is an experimental estimate, not an appraisal or financial recommendation.

## License

The previous README identified this project as MIT-licensed, but the repository does not currently include a standalone license file. Confirm the intended license terms before redistributing the code or dataset.
