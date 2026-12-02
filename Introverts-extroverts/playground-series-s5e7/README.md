# Personality Predictor
This project is a comparisson of different binary classification models, trained with different datasets
using the data of [Kaggle Competition](https://www.kaggle.com/competitions/playground-series-s5e7/) 

The best result was **XGBoost using Bagging** and no transformations are needed on the data, so it can include datapoints with NaN and unscaled values.

Scaling (MinMaxScaler) and class balancing (SMOTEENN) are steps of a Pipeline, so they are fitted only with training data in every cross-validation fold and never see the validation or holdout data.

### Results
Holdout split (35% of `train.csv`, never used for training). Classes are imbalanced (74% Extrovert), so the minority class metrics are reported:

| Metric | Bagging XGBoost |
|---|---|
| Accuracy | 0.968 |
| F1 (Introvert) | 0.938 |
| Precision / Recall (Introvert) | 0.937 / 0.940 |
| ROC AUC | 0.968 |
| 5-fold CV F1 (Introvert) | 0.939 ± 0.007 |

### Kaggle score (accuracy)
- Public score: 0.975708
- Private score: 0.968421

## Environment
- Python 3.11.13
- Virtual environment: `.venv`
- Complete dependencies listed on `requirements.txt` (for exact installation)
- Main dependencies listed on `requirements_main.txt` (for documentation and reading)

## Recreate environment

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

## Run app locally
- Execute from project's root folder: `python app.py`
- To test the API locally, type in the project folder in the Terminal: `python call-api.py`


## Open app in HuggingFace:
- https://huggingface.co/spaces/pixelciosa/Personality_prediction

## Example to test API
```python
client = Client("http://127.0.0.1:7860/")
result = client.predict(
	param_0=1,
	param_1=False,
	param_2=5,
	param_3=6,
	param_4=True,
	param_5=4,
    param_6=2,
	api_name="/predict"
)
print(result)
```

