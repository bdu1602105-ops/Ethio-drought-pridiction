# 🌾 Agricultural Drought Risk Prediction and Recommendation System — Ethiopia

Machine-learning system that predicts drought risk (**No Drought / Moderate Drought / Severe Drought**)
from climate, soil-moisture and regional data, and recommends crops and actions.
Includes a Streamlit dashboard ("Drought Intelligence").

## How it works
- **Models:** Decision Tree, Random Forest, XGBoost (tuned with `RandomizedSearchCV`, scored by macro F1).
- **Class imbalance:** SMOTENC oversampling, applied inside the cross-validation pipeline (no data leakage) plus class weights.
- **Model selection:** the best model is chosen by cross-validated macro F1; the test set is used once for the final report.
- **Baseline:** a "most frequent class" model is reported for comparison.
- **Explainability:** permutation feature importance.
- **Recommendations:** crops and actions for each predicted risk class (`recommendations.py`).
- **Interactive dashboard (Plotly):** Overview has a drought-risk map of Ethiopia and a class donut; Prediction has a risk gauge, probability chart and a map that marks the selected region; Performance has interactive model comparison, feature importance and confusion matrix. All visuals support hover, zoom and pan.

## Project structure
```
├── train_model.py        # trains and evaluates the models, saves model/
├── pipeline_utils.py     # helper used by the saved pipeline
├── recommendations.py    # crop/action recommendations
├── app.py                # Streamlit dashboard
├── requirements.txt
├── data.xlsx             # your dataset (sheet: Enhanced_Dataset)
└── model/                # created by train_model.py (commit this folder)
```

## Run it
```bash
pip install -r requirements.txt
python train_model.py --data data.xlsx --sheet Enhanced_Dataset
streamlit run app.py
```

In Google Colab: upload all `.py` files and `data.xlsx`, run `!pip install -q xgboost imbalanced-learn`,
then `!python train_model.py`, and download the `model/` folder.

## Deploy on Streamlit Cloud
1. Train the model and commit the `model/` folder together with the code.
2. Make sure `scikit-learn`, `imbalanced-learn` and `xgboost` versions in `requirements.txt` match the ones used for training.
3. On [share.streamlit.io](https://share.streamlit.io) choose this repo and set the main file to `app.py`.

## Adding SPI-3 (or any other feature)
Add the exact column name to `NUMERIC_FEATURES` in `train_model.py`, retrain, and the
dashboard input form updates automatically.

## Notes
- Check how `Drought_Risk_Category` was created. If it is a direct rule on the input columns,
  the model only re-learns that rule and scores will be unrealistically high.
- Predictions are decision support, not a replacement for local agricultural extension advice.
