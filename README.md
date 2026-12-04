# Traffic Forecasting at 4 Junctions

This project predicts the **number of vehicles per hour** at 4 road junctions.
I made it during my internship in summer 2025.

I tried simple models first and then more complex ones:

1. Linear and polynomial regression
2. Regression with trend + seasonality (Fourier terms)
3. Regression with lag features
4. A **hybrid model**: Linear Regression + XGBoost
5. Deep learning models: **RNN, LSTM and GRU** (PyTorch)

![Vehicle counts at all junctions](images/all_junctions.png)

## Dataset

[Traffic Prediction Dataset on Kaggle](https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset)

- 48,120 hourly records, from November 2015 to June 2017
- Columns: `DateTime`, `Junction`, `Vehicles`, `ID`
- Junctions 1, 2 and 3 have 14,592 rows each.
- Junction 4 has only 4,344 rows (data starts in 2017).

The dataset is not in this repo. Download `traffic.csv` from Kaggle and put it in the `data/` folder.

## What I did

### 1. Exploring the data
- Plotted vehicle counts for each junction.
- Used a 24-hour moving average to see the trend.
- Drew daily and weekly seasonal plots, a periodogram, and lag / ACF / PACF plots.

Traffic has a clear daily pattern: it is low at night and high in the day.

![Daily seasonality at junction 1](images/junction1_daily_seasonality.png)

### 2. Classic models
- **Linear / polynomial regression** on time only.
- **Trend + Fourier terms** (daily and weekly cycles) with `statsmodels` `DeterministicProcess`.
- **Lag features**: Fourier terms + the vehicle count of the previous hour (`lag1`).

### 3. Hybrid model (Linear Regression + XGBoost)
- First, a linear regression learns the trend and seasonality.
- Then XGBoost learns the **residuals** (the errors of the linear model).
- Final prediction = linear prediction + XGBoost prediction.
- Features: Fourier terms, lags (1, 2, 24, 168, 336 hours), weekend and holiday flags. Each junction uses a slightly different set.
- Split by time: 80% train, 10% validation, 10% test.

![Hybrid model at junction 1](images/hybrid_junction1.png)

### 4. Deep learning (RNN, LSTM, GRU)
- Input: the last 168 hours (1 week) of vehicle counts. Output: the next hour.
- 2 layers, 128 hidden units, dropout 0.3, Adam optimizer, early stopping.
- Data scaled to 0–1 with MinMaxScaler (fitted on the train set only).
- Same 80 / 10 / 10 time split.
- I also tried AdamW, RMSprop and SGD with momentum. Adam gave the best results.

## Results

### Test set (R², higher is better)

These models were tested on data they did not see during training.

| Model | Junction 1 | Junction 2 | Junction 3 | Junction 4 |
|---|---|---|---|---|
| Fourier + `lag1` (80/20 split) | 0.931 | 0.698 | **0.689** | 0.385 |
| Hybrid (Linear + XGBoost) | **0.962** | **0.888** | 0.616 | 0.535 |
| RNN | 0.922 | 0.813 | 0.585 | 0.507 |
| LSTM | 0.941 | 0.853 | 0.598 | 0.549 |
| GRU | 0.945 | 0.856 | 0.616 | **0.552** |

Main points:
- At **junctions 1 and 2**, the **hybrid model** is the best.
- **GRU** is the best deep learning model at every junction, and the best model overall at junction 4.
- At **junction 3**, the simple Fourier + `lag1` model has the highest score. This model uses an 80/20 split, so its test period is different from the other models.
- **Junctions 3 and 4** are hard for every model. Junction 3 has sudden spikes. Junction 4 has much less data.

### Early models (fitted and scored on the same data)

These models were not tested on separate data, so their scores look better than they really are. They are useful only to compare the first ideas with each other.

| Model | Junction 1 | Junction 2 | Junction 3 | Junction 4 |
|---|---|---|---|---|
| Linear regression on raw data | 0.49 | 0.44 | 0.10 | 0.00 |
| Linear regression on 24h moving average | 0.76 | 0.63 | 0.25 | 0.00 |
| Polynomial regression (degree 2) on moving average | 0.76 | 0.71 | 0.27 | 0.21 |
| Trend + Fourier terms | 0.855 | 0.712 | 0.310 | 0.347 |

More metrics (RMSE, MAE, MAPE, train and validation scores) are in the notebook.

![Hybrid model at junction 4](images/hybrid_junction4.png)

## Presentation

I made a presentation to explain this project:

- [English](docs/presentation_en.pdf)
- [Turkish](docs/presentation_tr.pdf) (original)

The two files have the same slides. They explain the data, the methods, the metrics and how RNN, LSTM and GRU work.

> **Note:** Some numbers in the presentation come from a different run, so a few RMSE and MAE values are not the same as in the notebook. The notebook and the tables in this README show the final results. The plots inside the slides still have Turkish labels.

## Project structure

```
junction-traffic-forecasting/
├── notebooks/
│   └── traffic_forecasting.ipynb   # all steps and results
├── images/                         # plots used in this README
├── docs/
│   ├── presentation_en.pdf         # project presentation (English)
│   └── presentation_tr.pdf         # project presentation (Turkish, original)
├── data/                           # put traffic.csv here (not in git)
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/ebrarkuz/junction-traffic-forecasting.git
cd junction-traffic-forecasting
pip install -r requirements.txt
# download traffic.csv from Kaggle into data/
jupyter notebook notebooks/traffic_forecasting.ipynb
```

You can also run the notebook on Kaggle. It finds the Kaggle dataset path automatically.

The deep learning cell trains 12 models (3 model types × 4 junctions). On a CPU this takes a long time. A GPU is better.

## Notes

- The comments and plot labels in the notebook are in **Turkish**. *Kavşak* means junction and *Araç Sayısı* means vehicle count.
- The outputs in the notebook come from the original run on Kaggle in August 2025. I cleaned the notebook after that and did not run it again.
- Results can change a little between runs because of random weights and GPU differences.
