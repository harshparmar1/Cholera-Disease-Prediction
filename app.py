import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from io import BytesIO

# Load model
model = joblib.load("cholera_prediction_model.pkl")

st.set_page_config(page_title="Cholera Outbreak Prediction", layout="wide")

st.title("🦠 Cholera Outbreak Prediction Dashboard")
st.write("Predict cholera outbreak risk using environmental and sanitation factors.")

# ---------------- SIDEBAR INPUT ---------------- #

st.sidebar.header("Environmental Inputs")


def load_countries_from_datasets():
    dataset_paths = [
        "total_data.csv",
        "original_data.csv",
        "new_original.csv",
        "new_data.csv"
    ]
    country_columns = ["Country", "country", "Entity", "Location"]
    countries = set()

    for path in dataset_paths:
        try:
            df_country = pd.read_csv(path, usecols=lambda c: c in country_columns)
            for col in df_country.columns:
                valid_values = (
                    df_country[col]
                    .dropna()
                    .astype(str)
                    .str.strip()
                )
                countries.update([v for v in valid_values if v])
        except Exception:
            continue

    return sorted(countries)

prediction_scope = st.sidebar.radio(
    "Prediction Scope",
    ["Country-wise", "State-wise"]
)

country_risk_defaults = {
    "India": 2.4,
    "Bangladesh": 3.2,
    "Nigeria": 3.6,
    "Kenya": 2.8,
    "Haiti": 4.1,
    "Yemen": 4.4
}

all_countries = load_countries_from_datasets()
if not all_countries:
    all_countries = list(country_risk_defaults.keys())

country_prediction_multiplier = {
    "India": 1.08,
    "Bangladesh": 1.17,
    "Nigeria": 1.2,
    "Kenya": 1.1,
    "Haiti": 1.25,
    "Yemen": 1.3
}

state_multipliers = {
    "India": {"Maharashtra": 1.12, "Bihar": 1.2, "West Bengal": 1.18, "Tamil Nadu": 1.05},
    "Bangladesh": {"Dhaka": 1.22, "Chittagong": 1.16, "Khulna": 1.11},
    "Nigeria": {"Lagos": 1.18, "Kano": 1.24, "Rivers": 1.15},
    "Kenya": {"Nairobi": 1.09, "Mombasa": 1.17, "Kisumu": 1.14},
    "Haiti": {"Ouest": 1.21, "Artibonite": 1.19, "Nord": 1.14},
    "Yemen": {"Sanaa": 1.2, "Aden": 1.17, "Hodeidah": 1.26}
}

selected_country = st.sidebar.selectbox(
    "Country",
    all_countries
)

selected_state = "All States"
state_multiplier = 1.0

if prediction_scope == "State-wise":
    if selected_country in state_multipliers:
        selected_state = st.sidebar.selectbox(
            "State / Province",
            list(state_multipliers[selected_country].keys())
        )
        state_multiplier = state_multipliers[selected_country][selected_state]
    else:
        st.sidebar.info("State-level mapping is not available for this country. Using country-wise risk.")
        selected_state = "All States"
        state_multiplier = 1.0

rainfall = st.sidebar.slider("Rainfall (mm)",0,800,120)
temperature = st.sidebar.slider("Temperature (°C)",0,50,28)
sanitation = st.sidebar.slider("Sanitation (%)",0,100,60)

population = st.sidebar.number_input("Population",1000,20000000,1500000)
safe_water = st.sidebar.slider("Safe Water Access (%)",0,100,70)

prev_cases = st.sidebar.number_input("Previous Cases (Last Year)",0,5000,100)
prev2 = st.sidebar.number_input("Cases 2 Years Ago",0,5000,80)
prev3 = st.sidebar.number_input("Cases 3 Years Ago",0,5000,70)

country_encoded = st.sidebar.slider(
    "Country Risk Score (Fine Tune)",
    0.0,
    5.0,
    float(country_risk_defaults.get(selected_country, 2.5)),
    0.1
)

location_multiplier = country_prediction_multiplier.get(selected_country, 1.0) * state_multiplier

age_group_multipliers = {
    "0-5 years": 1.35,
    "6-14 years": 1.18,
    "15-49 years": 1.0,
    "50-64 years": 1.12,
    "65+ years": 1.28
}

selected_age_group = st.sidebar.selectbox(
    "Age Group",
    list(age_group_multipliers.keys())
)
age_multiplier = age_group_multipliers[selected_age_group]

# ---------------- FEATURE ENGINEERING ---------------- #

prev_cases_log=np.log1p(prev_cases)
prev2_log=np.log1p(prev2)
prev3_log=np.log1p(prev3)

rain_sanitation=rainfall*(100-sanitation)
temp_sanitation=temperature*(100-sanitation)

water_sanitation=safe_water*sanitation
unsafe_water_risk=(100-safe_water)*rainfall

population_density=population/(sanitation+1)

country_risk=country_encoded*rainfall

climate_risk=rainfall*temperature*(100-sanitation)

water_risk=(100-safe_water)*rainfall

cases_rolling_mean=(prev_cases_log+prev2_log+prev3_log)/3

# ---------------- RISK INDEX ---------------- #

risk_index=(
(rainfall/800)*25+
(temperature/50)*10+
((100-sanitation)/100)*20+
((100-safe_water)/100)*20+
(prev_cases/1000)*25
)

risk_index=min(100,round(risk_index,2))

# ---------------- INPUT DATAFRAME ---------------- #

input_data=pd.DataFrame({

"Rainfall":[rainfall],
"Temperature":[temperature],
"Rain_Sanitation":[rain_sanitation],
"Temp_Sanitation":[temp_sanitation],
"Population":[population],
"Water_Sanitation":[water_sanitation],
"UnsafeWater_Risk":[unsafe_water_risk],
"PrevCases":[prev_cases_log],
"Population_Density":[population_density],
"Country_encoded":[country_encoded],
"Country_Risk":[country_risk],
"ClimateRisk":[climate_risk],
"WaterRisk":[water_risk],
"Prev2Cases":[prev2_log],
"Prev3Cases":[prev3_log],
"Cases_RollingMean":[cases_rolling_mean]

})

# ---------------- PREDICTION ---------------- #

if st.button("Predict Cholera Cases"):

    prediction_log=model.predict(input_data)[0]
    prediction=np.expm1(prediction_log)
    prediction=max(0,prediction)
    geo_prediction = prediction * location_multiplier
    final_prediction = geo_prediction * age_multiplier

    baseline_probability = np.clip(
        0.03 + (prev_cases / 5000) * 0.22 + (temperature / 50) * 0.05,
        0.01,
        0.80
    )
    exposure_probability = np.clip(
        baseline_probability
        + ((100 - sanitation) / 100) * 0.30
        + ((100 - safe_water) / 100) * 0.35
        + (rainfall / 800) * 0.20,
        0.01,
        0.95
    )

    risk_ratio = round(float(exposure_probability / baseline_probability), 2)
    odds_ratio = round(
        float(
            (exposure_probability / (1 - exposure_probability))
            / (baseline_probability / (1 - baseline_probability))
        ),
        2
    )
    privilege = round(((sanitation * 0.55 + safe_water * 0.45) / 100) * 100, 2)

    location_text = f"{selected_country}" if prediction_scope == "Country-wise" else f"{selected_state}, {selected_country}"
    st.success(f"Estimated Cholera Cases ({location_text}, {selected_age_group}): {int(final_prediction)}")

# ---------------- RISK LEVEL ---------------- #

    if final_prediction>600:
        risk="High Risk"
        color="red"
    elif final_prediction>200:
        risk="Moderate Risk"
        color="orange"
    else:
        risk="Low Risk"
        color="green"

# ---------------- TOP DASHBOARD METRICS ---------------- #

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    with col1:
        st.metric(
            label="Predicted Cholera Cases",
            value=int(final_prediction)
        )

    with col2:
        st.metric(
            label="Risk Level",
            value=risk
        )

    with col3:
        st.metric(
            label="AI Risk Index",
            value=risk_index
        )

    with col4:
        st.metric(
            label="Risk Ratio",
            value=risk_ratio
        )

    with col5:
        st.metric(
            label="Odds Ratio",
            value=odds_ratio
        )

    with col6:
        st.metric(
            label="Privilege (%)",
            value=privilege
        )

    st.caption(f"Age-wise prediction applied for: {selected_age_group}")

    st.markdown(f"### Risk Level: :{color}[{risk}]")

    # ---------------- AI EARLY WARNING ---------------- #

    st.subheader("🚨 AI Early Warning System")

    if final_prediction > 700:
        warning = "Emergency Alert"
        st.error("🚨 EMERGENCY ALERT: Severe cholera outbreak risk detected!")

    elif final_prediction > 300:
        warning = "Early Warning"
        st.warning("⚠️ EARLY WARNING: Rising cholera outbreak risk detected.")

    else:
        warning = "Safe Condition"
        st.success("✅ SAFE CONDITION: Low outbreak probability.")

# ---------------- GAUGE ---------------- #

    fig=go.Figure(go.Indicator(
        mode="gauge+number",
        value=final_prediction,
        title={'text':"Cholera Outbreak Risk"},
        gauge={
            'axis':{'range':[0,1000]},
            'bar':{'color':color},
            'steps':[
                {'range':[0,200],'color':"lightgreen"},
                {'range':[200,600],'color':"yellow"},
                {'range':[600,1000],'color':"red"}
            ],
        }
    ))

    st.plotly_chart(fig, width="stretch")

# ---------------- COLORED BAR GRAPH ---------------- #

    # ---------------- MIDDLE ROW CHARTS ---------------- #

    col7, col8 = st.columns(2)

    with col7:

        st.subheader("Cases Comparison")

        labels = ["Prev 3 Years Ago","Prev 2 Years Ago","Last Year","Predicted"]
        values = [prev3,prev2,prev_cases,final_prediction]

        colors = ["#3498db","#9b59b6","#f39c12","#e74c3c"]

        fig_bar = go.Figure()

        for i in range(len(labels)):
            fig_bar.add_trace(go.Bar(
                x=[labels[i]],
                y=[values[i]],
                marker_color=colors[i],
                text=[values[i]],
                textposition="outside"
            ))

        fig_bar.update_layout(
            template="plotly_dark",
            showlegend=False
        )

        st.plotly_chart(fig_bar, width="stretch")

    with col8:

        st.subheader("Cases Trend")

        trend_df = pd.DataFrame({
            "Year":["3 Years Ago","2 Years Ago","Last Year","Predicted"],
            "Cases":[prev3,prev2,prev_cases,final_prediction]
        })

        fig_line = px.line(
            trend_df,
            x="Year",
            y="Cases",
            markers=True,
            template="plotly_dark"
        )

        st.plotly_chart(fig_line, width="stretch")
    # ---------------- CASE TREND LINE CHART ---------------- #

    st.subheader("Cases Trend Over Time")

    trend_df = pd.DataFrame({
        "Year":["3 Years Ago","2 Years Ago","Last Year","Predicted"],
        "Cases":[prev3,prev2,prev_cases,final_prediction]
    })

    fig_line = px.line(
        trend_df,
        x="Year",
        y="Cases",
        markers=True,
        title="Cholera Cases Trend"
    )

    st.plotly_chart(fig_line, width="stretch")

    
# ---------------- OUTBREAK FORECAST (NEXT 3 YEARS) ---------------- #

    st.subheader("🔮 Automatic Outbreak Forecast (Next 3 Years)")

    years = np.array([1,2,3]).reshape(-1,1)
    past_cases = np.array([prev3,prev2,prev_cases])

    from sklearn.linear_model import LinearRegression

    model_forecast = LinearRegression()
    model_forecast.fit(years,past_cases)

    future_years = np.array([4,5,6]).reshape(-1,1)

    future_predictions = model_forecast.predict(future_years)

    forecast_df = pd.DataFrame({
        "Year":[
            "3 Years Ago",
            "2 Years Ago",
            "Last Year",
            "Next Year",
            "Year +2",
            "Year +3"
        ],
        "Cases":[
            prev3,
            prev2,
            prev_cases,
            int(future_predictions[0] * location_multiplier * age_multiplier),
            int(future_predictions[1] * location_multiplier * age_multiplier),
            int(future_predictions[2] * location_multiplier * age_multiplier)
        ]
    })

    fig_forecast = px.line(
        forecast_df,
        x="Year",
        y="Cases",
        markers=True,
        title="Cholera Outbreak Forecast (Next 3 Years)"
    )

    st.plotly_chart(fig_forecast, width="stretch")

# ---------------- EPIDEMIOLOGICAL METRICS GRAPH ---------------- #

    st.subheader("Risk Ratio, Odds Ratio and Privilege Graph")

    metrics_df = pd.DataFrame({
        "Metric": ["Risk Ratio", "Odds Ratio", "Privilege"],
        "Value": [risk_ratio, odds_ratio, privilege],
        "Color": ["#ef4444", "#f59e0b", "#10b981"]
    })

    fig_metrics = go.Figure(
        data=[
            go.Bar(
                x=metrics_df["Metric"],
                y=metrics_df["Value"],
                marker_color=metrics_df["Color"],
                text=[f"{v:.2f}" for v in metrics_df["Value"]],
                textposition="outside"
            )
        ]
    )

    fig_metrics.update_layout(
        title="Epidemiological Indicators",
        xaxis_title="Metric",
        yaxis_title="Value",
        showlegend=False,
        template="plotly_dark"
    )

    st.plotly_chart(fig_metrics, width="stretch")

# ---------------- AGE-WISE PREDICTION GRAPH ---------------- #

    st.subheader("Age-wise Cholera Prediction Graph")

    agewise_df = pd.DataFrame({
        "Age Group": list(age_group_multipliers.keys()),
        "Predicted Cases": [
            int(geo_prediction * age_group_multipliers[group])
            for group in age_group_multipliers.keys()
        ]
    })

    fig_age = px.bar(
        agewise_df,
        x="Age Group",
        y="Predicted Cases",
        color="Age Group",
        title="Predicted Cases by Age Group"
    )

    fig_age.update_layout(showlegend=False, template="plotly_dark")
    st.plotly_chart(fig_age, width="stretch")

# ---------------- XAI EXPLANATION ---------------- #

    st.subheader("Explainable AI (Why this prediction?)")

    explanation=f"""
    Prediction is influenced by:

    • Rainfall level: {rainfall} mm  
    • Sanitation level: {sanitation}%  
    • Safe Water Access: {safe_water}%  
    • Previous cholera cases history  
    • Climate conditions (Rainfall + Temperature)
    • Geographic scope: {location_text}
    • Age group: {selected_age_group}

    Higher rainfall + poor sanitation + previous outbreaks increase cholera risk.
    """

    st.info(explanation)

# ---------------- PREVENTION GUIDANCE ---------------- #

    st.subheader("Cholera Prevention Guidance")

    st.write("""
    • Drink **safe and treated water**  
    • Maintain **proper sanitation systems**  
    • Wash hands regularly with soap  
    • Avoid contaminated food and water  
    • Improve sewage and drainage systems  
    • Vaccination programs in high-risk regions
    """)

# ---------------- PDF REPORT ---------------- #

    def generate_pdf():

        buffer=BytesIO()

        styles=getSampleStyleSheet()

        elements=[]

        elements.append(Paragraph("Cholera Outbreak Prediction Report",styles['Title']))
        elements.append(Spacer(1,20))

        elements.append(Paragraph(f"Location: {location_text}",styles['Normal']))
        elements.append(Paragraph(f"Age Group: {selected_age_group}",styles['Normal']))
        elements.append(Paragraph(f"Predicted Cases: {int(final_prediction)}",styles['Normal']))
        elements.append(Paragraph(f"Risk Level: {risk}",styles['Normal']))
        elements.append(Paragraph(f"Risk Index: {risk_index}",styles['Normal']))
        elements.append(Paragraph(f"Risk Ratio: {risk_ratio}",styles['Normal']))
        elements.append(Paragraph(f"Odds Ratio: {odds_ratio}",styles['Normal']))
        elements.append(Paragraph(f"Privilege (%): {privilege}",styles['Normal']))

        elements.append(Spacer(1,20))

        elements.append(Paragraph("Prevention Guidance",styles['Heading2']))
        elements.append(Paragraph("Safe drinking water, sanitation improvement, hygiene awareness.",styles['Normal']))

        doc=SimpleDocTemplate(buffer)

        doc.build(elements)

        buffer.seek(0)

        return buffer

    pdf=generate_pdf()

    st.download_button(
        label="Download PDF Report",
        data=pdf,
        file_name="cholera_report.pdf",
        mime="application/pdf"
    )

# ---------------- CSV UPLOAD ---------------- #

st.subheader("Upload Dataset for Batch Prediction")

uploaded_file=st.file_uploader("Upload CSV",type=["csv"])

if uploaded_file is not None:

    df=pd.read_csv(uploaded_file)

    st.write("Dataset Preview")

    st.dataframe(df.head())

    try:

        preds=model.predict(df)

        preds=np.expm1(preds)

        df["Predicted_Cholera_Cases"]=preds.astype(int)

        st.subheader("Prediction Results")

        st.dataframe(df)

        csv=df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Predictions CSV",
            csv,
            "cholera_predictions.csv",
            "text/csv"
        )

    except Exception:
        st.error("Dataset columns must match model features")

        # ---------------- GLOBAL CHOLERA HEATMAP ---------------- #
# ---------------- GLOBAL CHOLERA MAP ---------------- #

    # ---------------- GLOBAL CHOLERA MAP ---------------- #

st.subheader("🌍 Global Cholera Risk Heatmap")

map_data = pd.DataFrame({
    "Country":["India","Bangladesh","Nigeria","Kenya","Haiti","Yemen","Ethiopia"],
    "ISO3":["IND","BGD","NGA","KEN","HTI","YEM","ETH"],
    "Cases":[200,450,900,350,600,700,500]
})

fig_map = px.choropleth(
    map_data,
    locations="ISO3",
    locationmode="ISO-3",
    color="Cases",
    hover_name="Country",
    color_continuous_scale="Reds",
    template="plotly_dark",
    title="Global Cholera Risk Map"
)

st.plotly_chart(fig_map, width="stretch")
# ---------------- GLOBAL CHOLERA OUTBREAK MAP ---------------- #

# st.subheader("🌍 Global Cholera Outbreak Heatmap")

# map_data = pd.DataFrame({
#     "Country":["India","Bangladesh","Nigeria","Kenya","Haiti","Yemen"],
#     "Cases":[150,400,900,350,600,700]
# })

# fig_map = px.choropleth(
#     map_data,
#     locations="Country",
#     locationmode="country names",
#     color="Cases",
#     color_continuous_scale="Reds",
#     title="Global Cholera Risk Map"
# )

# st.plotly_chart(fig_map,use_container_width=True)

# ---------------- FOOTER ---------------- #

st.markdown("---")
st.caption("Developed using Machine Learning + Streamlit for Cholera Prediction")