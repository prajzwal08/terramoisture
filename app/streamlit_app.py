"""TerraMoisture: performance at Dutch in-situ soil moisture sites.

Run locally with:  streamlit run app/streamlit_app.py
Data in app/data/ (Twente, DANS doi:10.17026/dans-znj-wyg5, CC BY 4.0; Raam, 4TU.ResearchData, CC0).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

DATA = Path(__file__).parent / "data"
DEPTHS = ["0-10", "10-30", "30-100"]
DEPTH_LABEL = {"0-10": "0-10 cm", "10-30": "10-30 cm", "30-100": "30-100 cm"}
METRICS = {"ubRMSE": "ubRMSE (m³ m⁻³)", "R": "R", "bias": "Bias (m³ m⁻³)", "RMSE": "RMSE (m³ m⁻³)"}
NETWORK_COLOUR = {"Twente": "#08519C", "Raam": "#E6550D"}
PRED_COLOUR = "#3776AB"
FONT = dict(family="Times New Roman, Times, serif", size=15, color="#111111")

st.set_page_config(page_title="TerraMoisture: Dutch sites", layout="wide")


@st.cache_data
def load():
    sites = pd.read_csv(DATA / "sites.csv")
    metrics = pd.read_csv(DATA / "metrics.csv", dtype={"depth": str})
    series = pd.read_parquet(DATA / "series.parquet")
    series["date"] = pd.to_datetime(series["date"])
    series["depth"] = series["depth"].astype(str)
    return sites, metrics, series


def colour_scale(values: pd.Series, metric: str) -> list:
    """Map metric values to RGB: dark blue = good, orange = poor."""
    v = values.to_numpy(float)
    good_high = metric == "R"
    lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
    t = np.clip((v - lo) / (hi - lo if hi > lo else 1.0), 0, 1)
    if good_high:
        t = 1 - t
    a, b = np.array([8, 81, 156]), np.array([230, 85, 13])
    rgb = (a[None] * (1 - t[:, None]) + b[None] * t[:, None]).round().astype(int)
    rgb[np.isnan(v)] = [150, 150, 150]
    return rgb.tolist()


sites, metrics, series = load()

with st.sidebar:
    st.header("Selection")
    networks = st.multiselect("Network", ["Twente", "Raam"], default=["Twente", "Raam"])
    depth = st.radio("Depth", DEPTHS, format_func=DEPTH_LABEL.get, horizontal=True)
    metric = st.selectbox("Map colour", list(METRICS), format_func=METRICS.get)
    headline_only = st.checkbox("Only the main comparison set (at least 365 observed days)", value=True)
    st.caption("Model: TerraMoisture, trained without any Dutch station. "
               "Metrics use observed days only.")

m = metrics[metrics.depth == depth].merge(sites.drop(columns="headline"), on="station_id")
m = m[m.network.isin(networks)]
if headline_only:
    m = m[m.headline]

st.title("Soil moisture at Dutch in-situ sites")

# summary row
c = st.columns(4)
c[0].metric("Sensor locations", f"{m.station_id.nunique()}")
c[1].metric("Median ubRMSE", f"{m.ubRMSE.median():.3f}" if len(m) else "-")
c[2].metric("Median R", f"{m.R.median():.2f}" if len(m) else "-")
c[3].metric("Median bias", f"{m.bias.median():+.3f}" if len(m) else "-")

left, right = st.columns([5, 7])

with left:
    if len(m):
        mm = m.assign(colour=colour_scale(m[metric], metric),
                      label=m.apply(lambda r: f"{r.site} ({r.network})\n{metric} {r[metric]:.3f}", axis=1))
        layer = pdk.Layer("ScatterplotLayer", mm, get_position="[longitude, latitude]", get_fill_color="colour",
                          get_line_color=[255, 255, 255], line_width_min_pixels=1, stroked=True,
                          get_radius=600, radius_min_pixels=6, pickable=True)
        view = pdk.ViewState(latitude=float(mm.latitude.mean()), longitude=float(mm.longitude.mean()), zoom=7.3)
        st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, map_style="light",
                                 tooltip={"text": "{label}"}))
        st.caption(f"Colour: {METRICS[metric]}, dark blue = better, orange = worse.")
    else:
        st.info("No site matches the selection.")

with right:
    options = m.sort_values(["network", "site"])
    if len(options):
        pick = st.selectbox("Site", options.station_id,
                            format_func=lambda s: f"{options.set_index('station_id').loc[s, 'site']} "
                                                  f"({options.set_index('station_id').loc[s, 'network']})")
        s = series[(series.station_id == pick)]
        obs_days = s[s.obs.notna()]
        if len(obs_days):
            pad = pd.Timedelta(days=60)
            s = s[(s.date >= obs_days.date.min() - pad) & (s.date <= obs_days.date.max() + pad)]
        for d in DEPTHS:
            sd = s[s.depth == d]
            if sd.obs.notna().sum() == 0:
                continue
            fig = go.Figure()
            fig.add_trace(go.Scattergl(x=sd.date, y=sd.obs, mode="markers", name="Observed",
                                       marker=dict(color="black", size=3)))
            fig.add_trace(go.Scattergl(x=sd.date, y=sd.pred, mode="lines", name="Predicted",
                                       line=dict(color=PRED_COLOUR, width=1.6)))
            r = metrics[(metrics.station_id == pick) & (metrics.depth == d)]
            note = (f"ubRMSE {r.ubRMSE.iloc[0]:.3f}  R {r.R.iloc[0]:.2f}  bias {r.bias.iloc[0]:+.3f}  "
                    f"n {int(r.n.iloc[0])}") if len(r) else ""
            fig.update_layout(height=230, margin=dict(l=10, r=10, t=30, b=10), font=FONT,
                              legend=dict(orientation="h", y=1.18, x=0), plot_bgcolor="white",
                              yaxis_title=f"{DEPTH_LABEL[d]} (m³ m⁻³)")
            fig.update_xaxes(showline=True, linecolor="black", gridcolor="#eeeeee")
            fig.update_yaxes(showline=True, linecolor="black", gridcolor="#eeeeee")
            st.plotly_chart(fig, width="stretch")
            st.caption(note)

st.subheader("Per-site metrics")
show = m[["site", "network", "land", "soil", "n", "ubRMSE", "R", "bias", "RMSE"]].sort_values(["network", "site"])
st.dataframe(show.style.format({"ubRMSE": "{:.3f}", "R": "{:.2f}", "bias": "{:+.3f}", "RMSE": "{:.3f}"}),
             hide_index=True, width="stretch")

st.caption("In-situ data: Twente soil moisture and temperature network, DANS doi:10.17026/dans-znj-wyg5 "
           "(CC BY 4.0). Raam catchment network, 4TU.ResearchData (CC0). "
           "Predictions: TerraMoisture, daily, read at the 20 m grid pixel containing each sensor. "
           "A relocated sensor counts as a separate location.")
