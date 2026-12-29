# Telco Customer Churn Prediction

Which customers should a telecom retention team review first? This Streamlit app uses a trained XGBoost classifier to score customer profiles from their contract, tenure, billing details, and subscribed services. On a held-out set of 1,409 customers, the model flagged 551 for review and identified 294 of the 374 customers who churned.

## Explore a customer profile

Open **Customer profile** and switch the example contract from **Month-to-month** to **Two year**, keeping the other fields fixed. Compare the churn score, the review flag, and the top SHAP contributions. Positive contributions push the prediction toward churn and negative contributions push it toward retention. The bars show changes in model log-odds. Changing a field shows how the model responds to that input.

For several customers, open **Batch scoring** and download the current profile as a CSV template. Keep the 19 column headers and add one profile per row. The app accepts up to 5,000 rows and 5 MB, then exports a score and review flag for each row in its original order. Use synthetic or anonymized profiles on a hosted instance.

## Model performance

The decision threshold was selected on out-of-fold training predictions to maximize F1. The app flags scores at or above approximately **0.2893**. On the held-out set, that threshold caught about four in five churners. Of the 551 customers flagged, 257 actually stayed.

| Recall | Precision | F1 | ROC-AUC | Average precision |
| ---: | ---: | ---: | ---: | ---: |
| 78.61% | 53.36% | 0.6357 | 0.8485 | 0.6586 |

## Run locally

Clone the repository and enter its directory. The trained model and preprocessing settings are included, so you can start scoring without training a model.

```sh
git clone https://github.com/Lokeshchaudhari24/customer-churn-prediction.git
cd customer-churn-prediction
```

**Linux** with Python 3.12

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**Windows PowerShell** with Python 3.12

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "streamlit>=1.50,<2" "pandas>=2.2,<4" "numpy>=1.26,<3" "xgboost==3.4.1"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit.

## How scoring works

[app.py](app.py) handles profile entry, CSV uploads, and the model report. [predict.py](predict.py) validates each profile and derives four features covering service count, new-customer status, automatic payments, and support coverage. It applies the saved transformations from [schema.json](schema.json) and passes the resulting features to the XGBoost model in [model.ubj](model.ubj). Both single-profile and batch predictions use this scoring path.
