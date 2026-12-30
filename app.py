import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Paddy Yield Predictor", page_icon="\U0001F33E", layout="wide")

st.markdown("""<style>
.stApp {background: linear-gradient(180deg, #f3faf0 0%, #ffffff 45%);}
.hero {background: linear-gradient(120deg, #14532d, #3f8f3a 60%, #c9a227);
       color: white; padding: 2rem 2.2rem; border-radius: 18px; margin-bottom: 1.2rem;}
.hero h1 {color: white; margin: 0; padding: 0;}
.hero p {margin: .5rem 0 0; opacity: .9;}
[data-testid="stSidebar"] {background: #eaf5e4;}
[data-testid="stMetric"] {background: white; box-shadow: 0 4px 14px rgba(20,83,45,.10);}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


bundle = load_model()
data = pd.read_csv("data/paddy.csv")
year = bundle["last_year"] + 1

st.markdown(f'<div class="hero"><h1>\U0001F33E Sri Lanka Paddy Yield Predictor</h1>'
            f'<p>District-level estimates for harvest year {year}, powered by CatBoost</p></div>',
            unsafe_allow_html=True)

with st.sidebar:
    st.header("Inputs")
    district = st.selectbox("District", bundle["districts"])
    season = st.radio("Season", ["Maha", "Yala"], horizontal=True)

past = data[(data["district"].str.title() == district.title())
            & (data["season"] == season)].sort_values("year")
if past.empty:
    st.error("No past data for this district and season.")
    st.stop()

with st.sidebar:
    area = st.number_input("Sown area (hectares)", min_value=1.0, step=500.0,
                           value=float(past["sown_area_ha"].iloc[-1]),
                           key=f"area_{district}_{season}",
                           help="Starts at the latest recorded value")

last = past["yield_kg_per_ha"].iloc[-1]
avg3 = past["yield_kg_per_ha"].tail(3).mean()
row = pd.DataFrame([{"district": district, "season": season, "year": year,
                     "sown_area_ha": area, "prev_yield": last,
                     "avg_prev3_yield": avg3}])
pred = bundle["model"].predict(row)[0]

predict_tab, model_tab = st.tabs(["Prediction", "Model performance"])

with predict_tab:
    a, b, c = st.columns(3)
    a.metric("Predicted yield", f"{pred:,.0f} kg/ha",
             f"{(pred - avg3) / avg3:+.1%} vs 3-season average", border=True)
    b.metric("Approx. production", f"{pred * area / 1000:,.0f} t", border=True,
             help="Uses sown area, so actual production may be lower")
    c.metric("Last recorded yield", f"{last:,.0f} kg/ha", border=True)

    st.subheader(f"{season} yield history")
    chart = past.set_index(past["year"].astype(str))[["yield_kg_per_ha"]]
    chart.columns = ["Recorded"]
    chart["Predicted"] = float("nan")
    chart.loc[chart.index[-1], "Predicted"] = last
    chart.loc[str(year)] = [float("nan"), pred]
    st.line_chart(chart, y_label="kg/ha", color=["#2e7d32", "#d98e04"])

with model_tab:
    with open("metrics.json") as f:
        m = json.load(f)
    st.write("Errors on the three most recent years (lower MAE and RMSE are better).")
    st.table(pd.DataFrame({"Linear Regression": m["baseline"],
                           "CatBoost": m["catboost"]}).round(2))
    st.warning("Accuracy is limited: R-squared is negative on the test years. "
               "Treat predictions as rough estimates.")
