"""Root Streamlit entrypoint for Beijing PM2.5 Air Quality Forecasting.

Launch locally with:
    uv run streamlit run streamlit_app.py
"""

from beijing_pm25.web.app import run_app

run_app()
