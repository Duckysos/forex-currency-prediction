import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

import streamlit as st

st.title("Future Forex Currency Price Prediction Model")

# Currency options: display name → exact column in dataset
options = {
    'AUSTRALIAN DOLLAR':    'AUSTRALIA - AUSTRALIAN DOLLAR/US$',
    'EURO':                 'EURO AREA - EURO/US$',
    'NEW ZEALAND DOLLAR':   'NEW ZEALAND - NEW ZELAND DOLLAR/US$',
    'GREAT BRITAIN POUNDS': 'UNITED KINGDOM - UNITED KINGDOM POUND/US$',
    'BRAZILIAN REAL':       'BRAZIL - REAL/US$',
    'CANADIAN DOLLAR':      'CANADA - CANADIAN DOLLAR/US$',
    'CHINESE YUAN':         'CHINA - YUAN/US$',
    'HONG KONG DOLLAR':     'HONG KONG - HONG KONG DOLLAR/US$',
    'INDIAN RUPEE':         'INDIA - INDIAN RUPEE/US$',
    'KOREAN WON':           'KOREA - WON/US$',
    'MEXICAN PESO':         'MEXICO - MEXICAN PESO/US$',
    'SOUTH AFRICAN RAND':   'SOUTH AFRICA - RAND/US$',
    'SINGAPORE DOLLAR':     'SINGAPORE - SINGAPORE DOLLAR/US$',
    'DANISH KRONE':         'DENMARK - DANISH KRONE/US$',
    'JAPANESE YEN':         'JAPAN - YEN/US$',
    'MALAYSIAN RINGGIT':    'MALAYSIA - RINGGIT/US$',
    'NORWEGIAN KRONE':      'NORWAY - NORWEGIAN KRONE/US$',
    'SWEDEN KRONA':         'SWEDEN - KRONA/US$',
    'SRILANKAN RUPEE':      'SRI LANKA - SRI LANKAN RUPEE/US$',
    'SWISS FRANC':          'SWITZERLAND - FRANC/US$',
    'NEW TAIWAN DOLLAR':    'TAIWAN - NEW TAIWAN DOLLAR/US$',
    'THAI BAHT':            'THAILAND - BAHT/US$',
}


def get_model_key(currency_name: str) -> str:
    return currency_name.replace(' ', '_').replace('$', '').replace('/', '_')


@st.cache_resource
def load_model(currency_name: str):
    """Load a pre-trained Prophet model from disk. Cached so it loads only once per currency."""
    key = get_model_key(currency_name)
    path = os.path.join('models', f'{key}_model.pkl')
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def make_forecast(currency_name: str, forecast_days: int) -> pd.DataFrame:
    """Load the saved Prophet model and generate a forecast."""
    model = load_model(currency_name)
    if model is None:
        st.error(
            f"No saved model found for {currency_name}. "
            "Please run `analysis.ipynb` to train and save models first."
        )
        return pd.DataFrame()

    future = model.make_future_dataframe(periods=forecast_days, freq='B')
    pred = model.predict(future)

    forecast_df = pred.tail(forecast_days)[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
    forecast_df = forecast_df.rename(columns={
        'ds': 'Date',
        'yhat': 'Forecast',
        'yhat_lower': 'Lower Bound',
        'yhat_upper': 'Upper Bound',
    })
    forecast_df = forecast_df.set_index('Date')
    return forecast_df


# --- UI ---
with st.form(key='user_form'):
    selected_option = st.selectbox('Choose a currency:', list(options.keys()))
    forecast_days = st.number_input(
        'Forecast horizon (days):',
        min_value=1,
        max_value=100,
        value=30,
        step=1,
    )
    submit_button = st.form_submit_button(label='Generate Predictions')

if submit_button:
    with st.spinner('Generating forecast…'):
        forecast_df = make_forecast(selected_option, int(forecast_days))

    if not forecast_df.empty:
        st.subheader(f"{selected_option} — next {forecast_days} day(s) forecast")
        st.line_chart(forecast_df[['Forecast', 'Lower Bound', 'Upper Bound']])
        st.dataframe(forecast_df.round(4))
