import streamlit as st

st.set_page_config(
    page_title="AI Traffic Intelligence",
    page_icon="🚦",
    layout="wide"
)

dashboard = st.Page(
    "backend/dashboard.py",
    title="Dashboard",
    icon="📊",
    default=True
)

live_camera = st.Page(
    "backend/pages/2_Real_Time_Camera.py",
    title="Real-Time Camera",
    icon="📹"
)

navigation = st.navigation(
    [dashboard, live_camera],
    position="sidebar"
)

navigation.run()