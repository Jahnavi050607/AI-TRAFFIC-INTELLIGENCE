
import subprocess
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Traffic Intelligence",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
OUTPUTS = ROOT / "outputs"

TRAFFIC_CSV = OUTPUTS / "traffic_analytics.csv"
LANE_CSV = OUTPUTS / "lane_density.csv"

UPLOADED_VIDEO = OUTPUTS / "uploaded_traffic.mp4"
RAW_VIDEO = OUTPUTS / "vehicle_detection.mp4"
PROCESSED_VIDEO = OUTPUTS / "vehicle_detection_web.mp4"


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #F3F6FA !important;
    color: #172B4D !important;
}

.block-container {
    max-width: 1300px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

#MainMenu, footer {
    visibility: hidden;
}

/* Header */

.hero {
    background: linear-gradient(120deg, #102A43, #087E8B);
    padding: 32px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 34px;
    font-weight: 750;
    margin: 0 0 8px 0;
}

.hero p {
    color: #E0F2F3 !important;
    font-size: 15px;
    margin: 0;
}

/* Section headings */

.section-title {
    color: #17324D !important;
    font-size: 23px;
    font-weight: 750;
    margin-top: 28px;
    margin-bottom: 15px;
}

/* Metric cards */

div[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #DCE5ED !important;
    border-radius: 15px !important;
    padding: 20px 18px !important;
    min-height: 112px;
    box-shadow: 0 3px 12px rgba(20, 50, 80, 0.045);
}

/* Metric headings */

div[data-testid="stMetric"] [data-testid="stMetricLabel"],
div[data-testid="stMetric"] [data-testid="stMetricLabel"] *,
div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {
    color: #263746 !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #263746 !important;
    font-size: 14px !important;
    font-weight: 650 !important;
}

/* Metric values */

div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
    color: #123B56 !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #123B56 !important;
    font-size: 30px !important;
    font-weight: 750 !important;
}

/* Upload card */

.upload-card {
    background: #FFFFFF;
    padding: 23px;
    border-radius: 15px;
    border: 1px solid #DCE5ED;
    margin-bottom: 14px;
}

.upload-card h3 {
    color: #17324D !important;
    margin: 0 0 8px 0;
    font-size: 21px;
}

.upload-card p {
    color: #526579 !important;
    margin: 0;
    font-size: 14px;
}

/* File uploader */

div[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 2px dashed #1596A3 !important;
    border-radius: 14px !important;
    padding: 18px !important;
}

div[data-testid="stFileUploader"] section {
    background: #F1F8FA !important;
    border-radius: 10px !important;
}

div[data-testid="stFileUploader"] section,
div[data-testid="stFileUploader"] section * {
    color: #243B53 !important;
    opacity: 1 !important;
}

div[data-testid="stFileUploader"] button {
    background: #087E8B !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
}

div[data-testid="stFileUploader"] button * {
    color: #FFFFFF !important;
}

/* Buttons */

div.stButton > button {
    background: #087E8B !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    padding: 11px 20px !important;
    font-weight: 650 !important;
}

div.stButton > button:hover {
    background: #06636D !important;
    color: #FFFFFF !important;
}

/* Chart */

div[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #DCE5ED;
    border-radius: 15px;
    padding: 10px;
}

/* Footer */

.footer {
    text-align: center;
    color: #64788B !important;
    padding: 28px 0 8px 0;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <h1>🚦 AI Traffic Intelligence</h1>
    <p>
        Smart Vehicle Detection |
        Traffic Monitoring |
        Adaptive Signal Control
    </p>
</div>
""", unsafe_allow_html=True)
st.page_link(
    "pages/2_Real_Time_Camera.py",
    label="📹 Open Real-Time Camera Monitoring",
    icon="📹"
)


# =====================================================
# 4. VIDEO UPLOAD
# =====================================================

st.markdown(
    '<div class="section-title">📤 Upload Traffic Video</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="upload-card">
    <h3>Analyse a New Traffic Video</h3>
    <p>
        Upload a traffic video to detect six vehicle categories
        and analyse the traffic condition.
    </p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose your traffic video",
    type=["mp4", "avi", "mov"],
    help="Select a traffic video from your computer."
)

if uploaded_file is not None:

    st.success(f"Selected video: {uploaded_file.name}")

    if st.button(
        "🚀 Start Traffic Analysis",
        use_container_width=True
    ):

        OUTPUTS.mkdir(parents=True, exist_ok=True)

        with st.spinner(
            "Detecting vehicles and analysing traffic. Please wait..."
        ):

            UPLOADED_VIDEO.write_bytes(
                uploaded_file.getbuffer()
            )

            detection_script = BACKEND / "detection.py"

            result = subprocess.run(
                [
                    sys.executable,
                    str(detection_script),
                    str(UPLOADED_VIDEO),
                    "--no-display"
                ],
                capture_output=True,
                text=True,
                cwd=str(BACKEND)
            )

            if result.returncode == 0:

                converter_script = BACKEND / "convert_video.py"

                conversion = subprocess.run(
                    [
                        sys.executable,
                        str(converter_script)
                    ],
                    capture_output=True,
                    text=True,
                    cwd=str(BACKEND)
                )

                if conversion.returncode == 0:

                    st.success(
                        "Traffic analysis completed successfully!"
                    )

                    st.rerun()

                else:

                    st.error(
                        "Detection completed, but video conversion failed."
                    )

                    st.code(conversion.stderr[-2000:])

            else:

                st.error("Vehicle detection failed.")

                st.code(result.stderr[-3000:])


# =====================================================
# 5. LOAD ANALYTICS
# =====================================================

if TRAFFIC_CSV.exists():

    df = pd.read_csv(TRAFFIC_CSV)

elif LANE_CSV.exists():

    df = pd.read_csv(LANE_CSV)

else:

    df = pd.DataFrame()


# =====================================================
# 6. TRAFFIC DASHBOARD
# =====================================================

if not df.empty:

    latest = df.iloc[-1]

    # Read latest frame values

    total = int(latest.get("total_vehicles", 0))

    unique = int(
        latest.get(
            "unique_tracked",
            latest.get("unique_vehicles", 0)
        )
    )

    traffic_level = str(
        latest.get("traffic_level", "N/A")
    )

    # =================================================
    # 7. TRAFFIC OVERVIEW
    # =================================================

    st.markdown(
        '<div class="section-title">📊 Traffic Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Vehicles in Latest Frame",
        total
    )

    c2.metric(
        "Unique Vehicles Tracked",
        unique
    )

    c3.metric(
        "Traffic Condition",
        traffic_level
    )

    c4.metric(
        "Total Frames Analysed",
        len(df)
    )

    # =================================================
    # 8. ALL SIX VEHICLE CATEGORIES
    # =================================================

    st.markdown(
        '<div class="section-title">🚘 Vehicle Categories</div>',
        unsafe_allow_html=True
    )

    bicycle = int(latest.get("bicycles", 0))
    cars = int(latest.get("cars", 0))
    motorcycles = int(latest.get("motorcycles", 0))
    buses = int(latest.get("buses", 0))
    trains = int(latest.get("trains", 0))
    trucks = int(latest.get("trucks", 0))

    # First row

    v1, v2, v3 = st.columns(3)

    v1.metric(
        "🚲 Bicycles",
        bicycle
    )

    v2.metric(
        "🚗 Cars",
        cars
    )

    v3.metric(
        "🏍️ Motorcycles",
        motorcycles
    )

    # Second row

    v4, v5, v6 = st.columns(3)

    v4.metric(
        "🚌 Buses",
        buses
    )

    v5.metric(
        "🚆 Trains",
        trains
    )

    v6.metric(
        "🚚 Trucks",
        trucks
    )

    # =================================================
    # 9. TRAFFIC TREND GRAPH
    # =================================================

    st.markdown(
        '<div class="section-title">📈 Traffic Trend Analysis</div>',
        unsafe_allow_html=True
    )

    if (
        "time_seconds" in df.columns
        and "total_vehicles" in df.columns
    ):

        chart_df = df[
            ["time_seconds", "total_vehicles"]
        ].copy()

        chart_df["time_seconds"] = pd.to_numeric(
            chart_df["time_seconds"],
            errors="coerce"
        )

        chart_df["total_vehicles"] = pd.to_numeric(
            chart_df["total_vehicles"],
            errors="coerce"
        )

        chart_df = chart_df.dropna()

        fig = px.area(
            chart_df,
            x="time_seconds",
            y="total_vehicles",
            labels={
                "time_seconds": "Time (seconds)",
                "total_vehicles": "Number of Vehicles"
            }
        )

        fig.update_traces(
            line=dict(
                color="#087E8B",
                width=3
            ),
            fillcolor="rgba(8,126,139,0.13)",
            hovertemplate=(
                "Time: %{x:.1f} seconds"
                "<br>Vehicles: %{y:.0f}"
                "<extra></extra>"
            )
        )

        fig.update_layout(
            template="plotly_white",
            height=440,

            margin=dict(
                l=85,
                r=35,
                t=45,
                b=75
            ),

            font=dict(
                family="Arial",
                size=14,
                color="#263746"
            ),

            xaxis=dict(
                title=dict(
                    text="Time (seconds)",
                    font=dict(
                        size=16,
                        color="#17324D"
                    ),
                    standoff=15
                ),
                tickfont=dict(
                    size=13,
                    color="#263746"
                ),
                tickformat=".0f",
                dtick=2,
                showgrid=False,
                showline=True,
                linecolor="#526579",
                zeroline=False
            ),

            yaxis=dict(
                title=dict(
                    text="Number of Vehicles",
                    font=dict(
                        size=16,
                        color="#17324D"
                    ),
                    standoff=15
                ),
                tickfont=dict(
                    size=13,
                    color="#263746"
                ),
                tickformat=".0f",
                dtick=5,
                gridcolor="#DCE5ED",
                rangemode="tozero",
                showline=False
            ),

            hovermode="x unified",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.warning(
            "Time or vehicle count data is missing from the CSV."
        )

    # =================================================
    # 10. ADAPTIVE TRAFFIC SIGNAL
    # =================================================

    st.markdown(
        '<div class="section-title">🚦 Adaptive Traffic Signal</div>',
        unsafe_allow_html=True
    )

    recent_vehicles = pd.to_numeric(
        df["total_vehicles"],
        errors="coerce"
    ).tail(30)

    average_vehicles = recent_vehicles.mean()

    if pd.isna(average_vehicles):
        average_vehicles = 0

    if average_vehicles <= 5:

        green_time = 15
        signal_status = "LOW TRAFFIC"

    elif average_vehicles <= 12:

        green_time = 30
        signal_status = "MEDIUM TRAFFIC"

    else:

        green_time = 45
        signal_status = "HIGH TRAFFIC"

    s1, s2 = st.columns(2)

    s1.metric(
        "Average Vehicles (Last 30 Frames)",
        f"{average_vehicles:.2f}"
    )

    s2.metric(
        "Suggested Green Signal Time",
        f"{green_time} seconds"
    )

    st.info(
        f"Traffic Status: {signal_status} | "
        f"Suggested green signal duration: {green_time} seconds"
    )

else:

    st.info(
        "Upload a traffic video above and start analysis "
        "to view your traffic dashboard."
    )


# =====================================================
# 11. PROCESSED VIDEO
# =====================================================

st.markdown(
    '<div class="section-title">🎥 Processed Traffic Video</div>',
    unsafe_allow_html=True
)

if (
    PROCESSED_VIDEO.exists()
    and PROCESSED_VIDEO.stat().st_size > 1000
):

    st.video(str(PROCESSED_VIDEO))

elif (
    RAW_VIDEO.exists()
    and RAW_VIDEO.stat().st_size > 1000
):

    st.info(
        "Processed video exists, but its browser-compatible "
        "version is not available yet."
    )

else:

    st.info(
        "Your processed video will appear here after analysis."
    )


# =====================================================
# 12. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    AI Traffic Intelligence |
    Intelligent Vehicle Detection and Traffic Monitoring
</div>
""", unsafe_allow_html=True)
