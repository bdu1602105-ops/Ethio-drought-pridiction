"""Drought Intelligence dashboard (Streamlit) with interactive visuals."""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st

from recommendations import generate_recommendations

MODEL_DIR = Path(__file__).parent / "model"
COLORS = {"No Drought": "#2E7D32", "Moderate Drought": "#F9A825", "Severe Drought": "#C62828"}
SEVERITY = {"no": 0, "moderate": 50, "severe": 100}  # weights for the 0-100 risk score

# Approximate region centres (lat, lon) used to place regions on the map.
REGION_COORDS = {
    "amhara": (11.5, 38.0), "oromia": (8.0, 38.5), "tigray": (14.0, 38.8),
    "afar": (11.7, 41.0), "snnp": (6.5, 37.0), "somali": (6.5, 44.0),
    "benishangul": (10.5, 35.0), "gambela": (8.0, 34.2), "harari": (9.3, 42.15),
    "diredawa": (9.6, 41.85), "addisababa": (9.03, 38.74), "sidama": (6.7, 38.5),
    "southwest": (7.2, 36.3), "central": (7.5, 38.0), "south": (5.8, 36.8),
}

st.set_page_config(page_title="Drought Intelligence", page_icon="🌾", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_DIR / "best_drought_model.joblib")


@st.cache_data
def load_metadata():
    with open(MODEL_DIR / "metadata.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv(name):
    path = MODEL_DIR / name
    return pd.read_csv(path) if path.exists() else None


def show(fig):
    st.plotly_chart(fig, width="stretch")


def find_coords(region):
    name = "".join(ch for ch in str(region).lower() if ch.isalpha())
    for key, coords in REGION_COORDS.items():
        if key in name or name in key:
            return coords
    return None


def region_summary(pred):
    """Share of predicted drought per region (from the held-out test predictions)."""
    rows = []
    for region, s in pred.groupby("Region")["Predicted_Drought_Risk"]:
        coords = find_coords(region)
        if coords is None:
            continue
        s = s.astype(str).str.lower()
        rows.append({
            "Region": region, "Records": len(s), "lat": coords[0], "lon": coords[1],
            "At_risk_pct": round((~s.str.contains("no drought")).mean() * 100, 1),
            "Severe_pct": round(s.str.contains("severe").mean() * 100, 1),
        })
    return pd.DataFrame(rows)


def ethiopia_map(summary=None, highlight=None):
    """Interactive map. `summary` = regional bubbles; `highlight` = (region, label) star."""
    if summary is not None and not summary.empty:
        fig = px.scatter_geo(
            summary, lat="lat", lon="lon", size="Records", color="At_risk_pct",
            color_continuous_scale=["#2E7D32", "#F9A825", "#C62828"], range_color=(0, 100),
            hover_name="Region", size_max=45,
            hover_data={"lat": False, "lon": False, "Records": True,
                        "At_risk_pct": ":.0f", "Severe_pct": ":.0f"},
            labels={"At_risk_pct": "% at risk", "Severe_pct": "% severe"},
        )
    else:
        fig = go.Figure(go.Scattergeo())
    if highlight:
        coords = find_coords(highlight[0])
        if coords:
            fig.add_trace(go.Scattergeo(
                lat=[coords[0]], lon=[coords[1]], mode="markers+text", text=[highlight[0]],
                textposition="top center", name="Selected",
                marker=dict(size=22, symbol="star", color=COLORS.get(highlight[1], "#607D8B"),
                            line=dict(width=2, color="black")),
                hovertext=f"{highlight[0]}: {highlight[1]}", hoverinfo="text",
            ))
    fig.update_geos(
        scope="africa", lataxis_range=[3, 15.5], lonaxis_range=[32, 48],
        showcountries=True, countrycolor="#555", showland=True, landcolor="#F1F8E9",
        showocean=True, oceancolor="#E3F2FD", showlakes=False,
    )
    fig.update_layout(height=470, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"))
    return fig


def risk_gauge(score, label):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"suffix": " / 100"},
        title={"text": f"Drought risk score<br><b>{label}</b>"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#37474F"},
               "steps": [{"range": [0, 33], "color": "#A5D6A7"},
                         {"range": [33, 66], "color": "#FFE082"},
                         {"range": [66, 100], "color": "#EF9A9A"}]},
    ))
    fig.update_layout(height=330, margin=dict(l=20, r=20, t=80, b=10))
    return fig


if not (MODEL_DIR / "best_drought_model.joblib").exists():
    st.error("Model not found. Run `python train_model.py` first and commit the `model/` folder.")
    st.stop()

model, meta = load_model(), load_metadata()
classes = meta["classes"]
pred_df = load_csv("drought_predictions.csv")
summary = region_summary(pred_df) if pred_df is not None else None

st.sidebar.title("🌾 Drought Intelligence")
st.sidebar.caption(meta["project"])
page = st.sidebar.radio("Navigate", ["Overview", "Prediction Interface", "Model Performance"])
if meta["sklearn_version"] != sklearn.__version__:
    st.sidebar.warning(
        f"Model trained with scikit-learn {meta['sklearn_version']}, "
        f"app runs {sklearn.__version__}. Pin the same version in requirements.txt."
    )

# ---------------------------------------------------------------- Overview
if page == "Overview":
    st.title("Agricultural Drought Risk in Ethiopia")
    st.write("Predicts drought risk (No / Moderate / Severe) from climate, soil-moisture and "
             "regional inputs, and suggests crops and actions. Hover, zoom and click the visuals below.")
    m = meta["test_metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best model", meta["best_model"])
    c2.metric("Accuracy", f"{m['Accuracy']:.1%}")
    c3.metric("Macro F1", f"{m['F1_Macro']:.2f}")
    c4.metric("Severe-drought recall", f"{m['Severe_Drought_Recall']:.1%}")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Drought risk map")
        show(ethiopia_map(summary))
        st.caption("Bubble size = number of records, colour = % predicted at risk (held-out test data). "
                   "Positions are approximate region centres.")
    with right:
        st.subheader("Class distribution")
        counts = pd.Series(meta["class_counts"], name="Records").rename_axis("Class").reset_index()
        fig = px.pie(counts, names="Class", values="Records", hole=0.5,
                     color="Class", color_discrete_map=COLORS)
        fig.update_layout(height=470, margin=dict(l=0, r=0, t=10, b=0))
        show(fig)

# ---------------------------------------------------------------- Prediction
elif page == "Prediction Interface":
    st.title("Predict drought risk")
    inputs = {}
    cols = st.columns(3)
    for i, feat in enumerate(meta["numeric_features"]):
        lo, med, hi = meta["numeric_ranges"][feat]
        inputs[feat] = cols[i % 3].number_input(feat.replace("_", " "), float(lo), float(hi), float(med))
    for i, feat in enumerate(meta["categorical_features"]):
        inputs[feat] = cols[i % 3].selectbox(feat.replace("_", " "), meta["categories"][feat])

    if st.button("Predict", type="primary"):
        row = pd.DataFrame([inputs])[meta["numeric_features"] + meta["categorical_features"]]
        probs = model.predict_proba(row)[0]
        label = classes[int(probs.argmax())]
        score = sum(p * next((v for k, v in SEVERITY.items() if c.lower().startswith(k)), 0)
                    for p, c in zip(probs, classes))
        rec = generate_recommendations(label)

        st.subheader(f"Predicted risk: {label}")
        g, p, mp = st.columns([2, 2, 3])
        with g:
            show(risk_gauge(score, label))
        with p:
            fig = px.bar(x=classes, y=probs, color=classes, color_discrete_map=COLORS,
                         labels={"x": "", "y": "Probability"})
            fig.update_layout(height=330, showlegend=False, yaxis_range=[0, 1],
                              margin=dict(l=10, r=10, t=30, b=10), title="Class probabilities")
            show(fig)
        with mp:
            region_key = next((f for f in meta["categorical_features"] if f.lower() == "region"), None)
            highlight = (inputs[region_key], label) if region_key else None
            show(ethiopia_map(summary, highlight))
        st.success(f"**Recommended crops:** {rec['Recommended_Crops']}")
        st.info(f"**Recommended actions:** {rec['Recommended_Actions']}")

# ---------------------------------------------------------------- Performance
else:
    st.title("Model performance")
    comp = load_csv("model_comparison.csv")
    if comp is not None:
        st.subheader("Model comparison")
        metrics = ["CV_F1_Macro", "Accuracy", "F1_Macro", "Severe_Drought_Recall"]
        long = comp.melt(id_vars="Model", value_vars=metrics, var_name="Metric", value_name="Score")
        fig = px.bar(long, x="Model", y="Score", color="Metric", barmode="group", range_y=[0, 1])
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
        show(fig)
        with st.expander("Show table"):
            st.dataframe(comp.drop(columns=["Best_Parameters"]))
        st.caption("The best model is chosen by cross-validated macro F1. "
                   f"Baseline (always predict the most common class) macro F1: {meta['baseline_f1_macro']:.2f}.")

    left, right = st.columns(2)
    imp = load_csv("feature_importance.csv")
    if imp is not None:
        with left:
            st.subheader("Feature importance")
            fig = px.bar(imp.sort_values("Importance_Mean"), x="Importance_Mean", y="Feature",
                         orientation="h", error_x="Importance_Std")
            fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
            show(fig)
    if pred_df is not None:
        with right:
            st.subheader("Confusion matrix")
            cm = pd.crosstab(pred_df["Actual_Drought_Risk"], pred_df["Predicted_Drought_Risk"]
                             ).reindex(index=classes, columns=classes, fill_value=0)
            fig = px.imshow(cm, text_auto=True, color_continuous_scale="Greens",
                            labels=dict(x="Predicted", y="Actual", color="Records"))
            fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
            show(fig)
