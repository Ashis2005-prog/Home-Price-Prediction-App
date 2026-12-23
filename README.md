# 🏠 House Price Prediction

A Streamlit web app that estimates house prices (in lakh ₹) across cities in Odisha, using a linear regression model.

**Live app:** https://ashis2005-prog-home-price-prediction-app-app-58ryi8.streamlit.app/

## Features

Enter the details of a house and get an estimated price:

| Category | Inputs |
|---|---|
| Size | Area (sq ft), bedrooms, bathrooms, floors |
| Property | Type, furnishing status, age, parking spaces |
| Location | Locality, distance to city centre |
| Amenities | Nearby school, nearby hospital, public transport |

**Localities:** Balasore, Berhampur, Bhubaneswar, Cuttack, Khurda, Puri, Rourkela, Sambalpur

## Model

- **Algorithm:** Multiple linear regression (scikit-learn)
- **Data:** 1,000 house records, split 80% for training and 20% for testing
- **Preprocessing:** One-hot encoding of text columns

| Metric (test data) | Value |
|---|---|
| R² | 0.895 |
| RMSE | 19.74 lakh |
| MAE | 12.66 lakh |

## Project structure

```
├── app.py                            # Streamlit app
├── home_price_prediction_model.pkl   # Trained model
├── house_price_prediction.ipynb      # Training notebook
├── requirements.txt                  # Dependencies
└── README.md
```

## Run locally

```bash
git clone https://github.com/ashis2005-prog/home-price-prediction-app.git
cd home-price-prediction-app
pip install -r requirements.txt
streamlit run app.py
```

The app loads the saved model, so the dataset is not needed to run it. To retrain with the notebook, supply `house_price_prediction_dataset.csv` (not included in this repository) and update its path in the first code cell.

## Limitations

- The estimate is for learning purposes and is not a property valuation.
- A linear model can give unrealistic results, including negative prices, for some small or low-value houses.

## Future improvements

- Use the log of price and area. In the notebook this raises test R² to 0.968 and lowers MAE to 7.12 lakh.
