# Paddy Yield Prediction (CM4371)

## Description
Predicts district-level paddy yield for Maha and Yala seasons using CatBoost, with Linear Regression as baseline.

## Dataset
Department of Census and Statistics paddy statistics, via the Kaggle upload by tharindumadhusanka9 (MIT licence listed).
https://www.kaggle.com/datasets/tharindumadhusanka9/paddy-cultivation-statics-in-sri-lanka

## Setup and run
    pip install -r requirements.txt
    python prepare_data.py
    python train.py
    streamlit run app.py

## Acknowledgements
Data: Department of Census and Statistics, Sri Lanka (via Kaggle).

## Published dataset
https://www.kaggle.com/datasets/sudeshkavinda/sri-lanka-paddy-yield-by-district-2005-2023
