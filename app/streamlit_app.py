"""TerraMoisture at Dutch in-situ soil moisture sites.

Run locally from the repository root:  streamlit run app/streamlit_app.py
Data in app/data/ (Twente, DANS doi:10.17026/dans-znj-wyg5, CC BY 4.0; Raam, 4TU.ResearchData, CC0).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
DEPTHS = ["0-10", "10-30", "30-100"]
DEPTH_LABEL = {"0-10": "0-10 cm", "10-30": "10-30 cm", "30-100": "30-100 cm"}
METRICS = {"ubRMSE": "ubRMSE (m³ m⁻³)", "R": "R", "bias": "Bias (m³ m⁻³)"}
BLUE, ORANGE, GREY = "#08519C", "#E6550D", "#9a9a9a"
PRED_COLOUR = "#3776AB"
FONT = dict(family="Times New Roman, Times, serif", size=14, color="#1a1a1a")
CHART_CONFIG = {"displaylogo": False, "displayModeBar": "hover",
                "toImageButtonOptions": {"format": "png", "scale": 3}}

st.set_page_config(page_title="TerraMoisture: Dutch sites", layout="wide")

# White, minimal, serif. The light theme is pinned in .streamlit/config.toml.
st.markdown(
    """
    <style>
      #MainMenu, footer, [data-testid="stToolbar"] {visibility: hidden;}
      .block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1450px;}
      html, body {font-family: "Times New Roman", Times, Georgia, serif;}
      h1 {font-size: 1.6rem; font-weight: 600; margin-bottom: 0.1rem;}
      h3 {font-size: 1.15rem; font-weight: 600;}
      [data-testid="stMetricValue"] {font-size: 1.3rem;}
      [data-testid="stMetricLabel"] {font-size: 0.82rem; color: #666;}
      section[data-testid="stSidebar"] {border-right: 1px solid #e8e8e4; background: #ffffff;}
      div[data-testid="stExpander"] details {border: 1px solid #e8e8e4; border-radius: 3px;}
      @media (max-width: 640px) {
        .block-container {padding: 1rem 0.7rem;}
        h1 {font-size: 1.3rem;}
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load():
    sites = pd.read_csv(DATA / "sites.csv")
    metrics = pd.read_csv(DATA / "metrics.csv", dtype={"depth": str})
    series = pd.read_parquet(DATA / "series.parquet")
    series["date"] = pd.to_datetime(series["date"])
    series["depth"] = series["depth"].astype(str)
    return sites, metrics, series


def site_map(m: pd.DataFrame, metric: str, selected: str, view_key: str) -> go.Figure:
    """Sensor locations on a white basemap, coloured by the metric. Click a marker to select it."""
    v = m[metric].to_numpy(float)
    if metric == "bias":
        lim = float(np.nanmax(np.abs(v))) if len(v) else 0.1
        scale, cmin, cmax = [[0, ORANGE], [0.5, "#f2f2f2"], [1, BLUE]], -lim, lim
    else:
        scale = [[0, BLUE], [1, ORANGE]] if metric == "ubRMSE" else [[0, ORANGE], [1, BLUE]]
        cmin, cmax = float(np.nanpercentile(v, 5)), float(np.nanpercentile(v, 95))
    hover = [f"<b>{r.site}</b> ({r.network})<br>{r.land}, {r.soil}<br>{metric} {getattr(r, metric):.3f}"
             for r in m.itertuples()]
    fig = go.Figure(go.Scattermap(
        lat=m.latitude, lon=m.longitude, mode="markers", customdata=np.stack([m.station_id], axis=-1),
        hovertext=hover, hoverinfo="text", unselected=dict(marker=dict(opacity=1)),
        marker=dict(size=13, color=v, colorscale=scale, cmin=cmin, cmax=cmax,
                    colorbar=dict(title=dict(text=METRICS[metric], side="right"), thickness=10, len=0.6,
                                  outlinewidth=0))))
    sel = m[m.station_id == selected]
    if len(sel):
        fig.add_trace(go.Scattermap(lat=sel.latitude, lon=sel.longitude, mode="markers", hoverinfo="skip",
                                    marker=dict(size=22, color="rgba(0,0,0,0.85)", opacity=0.35)))
    fig.update_layout(map=dict(style="carto-positron", zoom=7.1,
                               center=dict(lat=float(m.latitude.mean()), lon=float(m.longitude.mean()))),
                      height=520, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, font=FONT,
                      clickmode="event+select", uirevision=view_key)   # keep the zoom across clicks
    return fig


def depth_plot(sd: pd.DataFrame, d: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=sd.date, y=sd.obs, mode="markers", name="Observed",
                               marker=dict(color="black", size=3)))
    fig.add_trace(go.Scattergl(x=sd.date, y=sd.pred, mode="lines", name="Predicted",
                               line=dict(color=PRED_COLOUR, width=1.6)))
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=28, b=10), font=FONT,
                      legend=dict(orientation="h", y=1.2, x=0), plot_bgcolor="white", paper_bgcolor="white",
                      yaxis_title=f"{DEPTH_LABEL[d]} (m³ m⁻³)")
    fig.update_xaxes(showline=True, linecolor="black", gridcolor="#eeeeee")
    fig.update_yaxes(showline=True, linecolor="black", gridcolor="#eeeeee")
    return fig


sites, metrics, series = load()

with st.sidebar:
    networks = st.multiselect("Network", ["Twente", "Raam"], default=["Twente", "Raam"])
    depth = st.radio("Depth on the map", DEPTHS, format_func=DEPTH_LABEL.get, horizontal=True)
    metric = st.radio("Map colour", list(METRICS), format_func=METRICS.get)
    main_set = st.checkbox("Only locations with at least 365 observed days", value=True)

m = metrics[metrics.depth == depth].merge(sites.drop(columns="headline"), on="station_id")
m = m[m.network.isin(networks)]
if main_set:
    m = m[m.headline]
m = m.sort_values(["network", "site"]).reset_index(drop=True)

st.title("Soil moisture at Dutch in-situ sites")
st.caption("TerraMoisture estimates compared with in-situ observations of the Twente and Raam networks. "
           "No Dutch station was used to train the model.")

c = st.columns(4)
c[0].metric("Sensor locations", f"{len(m)}")
c[1].metric(f"Median ubRMSE, {DEPTH_LABEL[depth]}", f"{m.ubRMSE.median():.3f}" if len(m) else "-")
c[2].metric(f"Median R, {DEPTH_LABEL[depth]}", f"{m.R.median():.2f}" if len(m) else "-")
c[3].metric(f"Median bias, {DEPTH_LABEL[depth]}", f"{m.bias.median():+.3f}" if len(m) else "-")

if not len(m):
    st.info("No location matches the selection.")
    st.stop()

if st.session_state.get("station") not in set(m.station_id):
    st.session_state["station"] = m.station_id.iloc[0]

left, right = st.columns([5, 6], gap="large")

with left:
    fig = site_map(m, metric, st.session_state["station"], ",".join(networks))
    event = st.plotly_chart(fig, width="stretch", key="map", on_select="rerun", selection_mode="points",
                            config={"displaylogo": False, "displayModeBar": False, "scrollZoom": True})
    st.caption(f"Click a location to show its time series. Colour: {METRICS[metric]} at {DEPTH_LABEL[depth]}.")
    # A map selection survives reruns, so act only on a new click of a location that is on the map.
    # Otherwise an old selection would undo a choice made in the list or after a filter change.
    for p in (event.selection or {}).get("points", []) if event is not None else []:
        cd = p.get("customdata")
        picked = cd[0] if isinstance(cd, (list, tuple)) else cd
        if picked in set(m.station_id) and picked != st.session_state.get("last_click"):
            st.session_state["last_click"] = picked
            if picked != st.session_state["station"]:
                st.session_state["station"] = picked
                st.rerun()
        break

with right:
    names = dict(zip(m.station_id, m.site + " (" + m.network + ")"))
    st.selectbox("Location", list(m.station_id), key="station", format_func=names.get)
    sid = st.session_state["station"]
    info = sites.set_index("station_id").loc[sid]
    st.caption(f"{info.land}, {info.soil} · {info.latitude:.4f} N, {info.longitude:.4f} E · "
               f"observed {info['first']} to {info['last']}")
    s = series[series.station_id == sid]
    observed = s[s.obs.notna()]
    if len(observed):
        pad = pd.Timedelta(days=60)
        s = s[(s.date >= observed.date.min() - pad) & (s.date <= observed.date.max() + pad)]
    shown = 0
    for d in DEPTHS:
        sd = s[s.depth == d]
        if sd.obs.notna().sum() == 0:
            continue
        st.plotly_chart(depth_plot(sd, d), width="stretch", key=f"ts_{d}", config=CHART_CONFIG)
        r = metrics[(metrics.station_id == sid) & (metrics.depth == d)]
        if len(r):
            r = r.iloc[0]
            st.caption(f"ubRMSE {r.ubRMSE:.3f} · R {r.R:.2f} · bias {r.bias:+.3f} · RMSE {r.RMSE:.3f} · "
                       f"{int(r.n)} observed days")
        shown += 1
    if not shown:
        st.info("No observations at this location.")

st.subheader("All locations")
table = m[["site", "network", "land", "soil", "n", "ubRMSE", "R", "bias", "RMSE"]]
st.dataframe(table.style.format({"ubRMSE": "{:.3f}", "R": "{:.2f}", "bias": "{:+.3f}", "RMSE": "{:.3f}"}),
             hide_index=True, width="stretch")

with st.expander("About the data"):
    st.markdown(
        """
**In-situ observations.** Twente network (22 sites in the east of the Netherlands, 2016 to
December 2020, DANS, doi:10.17026/dans-znj-wyg5, CC BY 4.0) and Raam network (15 sites in the
south, April 2016 to April 2019, 4TU.ResearchData, CC0). Most sensors sit at 5, 10, 20, 40 and 80 cm. At four Twente sites the 80 cm sensor is replaced by a
second sensor at 5 or 10 cm. Twente values were kept when the provider's quality flag marked them good or dubious (as in ISMN)
and they lay between 0 and 0.7 m³ m⁻³. Raam values were kept between 0 and 0.6 m³ m⁻³. The Raam
data authors had already removed bad periods. The values were converted to UTC and averaged to
hourly values, and sensors at the same depth were averaged. A daily mean was kept when it had at
least 6 hourly values. The depths were then averaged into the three model layers: 0-10 cm
(5 and 10 cm), 10-30 cm (20 cm) and 30-100 cm (40 and 80 cm). No gaps were filled. A sensor that
was moved counts as a separate location, each with its own period.

**Land cover and soil.** Twente: land cover from the CBS land use map 2017 (Bestand Bodemgebruik),
checked against the 2025 crop register (Basisregistratie Gewaspercelen), and soil from the station
table of van der Velde et al. (2023), based on the BOFEK2020 soil map. Raam: land use and soil from
Benninga et al. (2018). The classes are grouped into broad land-cover and soil types.

**Model estimates.** TerraMoisture was trained on 2016-2022 in-situ observations from stations
worldwide (ISMN, ICOS, AmeriFlux). No Dutch station was used in training, and the model was applied
here without change. For each location the model estimated a 2.24 km × 2.24 km area centred on the
sensor, every day from 2016 to 2025. The value shown is read from the 20 m output grid at the sensor.
Estimates are limited to 0-1 m³ m⁻³.

**Metrics.** Computed on days with an observation only. n is the number of such days. Bias is the
mean of estimate minus observation. ubRMSE is the root-mean-square difference after removing the
bias. R is the Pearson correlation of the daily values. By default only locations with at least
365 observed days at a depth are shown. Locations with fewer than 90 observed days at a depth
are not included.

**Licences.** Observations: Twente CC BY 4.0, Raam CC0. Estimates and metrics: CC BY 4.0. Code:
MIT. See `DATA_LICENSE.md` in the repository.
        """
    )
