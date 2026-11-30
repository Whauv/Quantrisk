"""Standalone prototype for the anime.js hero and KPI widgets.

Run with:
    python -m streamlit run src/quantrisk/dashboard/animated_demo.py

This demo is intentionally isolated from the main dashboard so the animated
components can be evaluated without touching app.py.
"""

from __future__ import annotations

import streamlit as st

from quantrisk.dashboard.animated import KpiCard, animated_hero, animated_kpi_row


def main() -> None:
    """Render the animated-widget prototype page."""
    st.set_page_config(page_title="Quantrisk · Animated Prototype", layout="wide")
    light_theme = st.toggle("Light theme", value=False)

    animated_hero(
        title="Quantrisk Dashboard",
        eyebrow="Regime Analytics Workspace",
        copy=(
            "Explore how market regimes reshape returns, cross-asset risk, stress losses, "
            "and portfolio behavior across time."
        ),
        chips=[
            "Current regime: Bull",
            "Model states: 4",
            "Largest weight: sp500 35%",
            "Data through: 2026-11-29",
        ],
        light_theme=light_theme,
    )

    st.write("")

    animated_kpi_row(
        [
            KpiCard(label="Current Regime Confidence", value=87.4, copy="Model confidence", suffix="%", decimals=1),
            KpiCard(label="S&P 500 3M Return", value=6.2, copy="Recent market momentum", suffix="%", decimals=1),
            KpiCard(label="Regime 95% VaR", value=-2.35, copy="Historical simulation", suffix="%", decimals=2),
            KpiCard(label="Feature Count", value=42, copy="1,280 clean observations", decimals=0),
        ],
        light_theme=light_theme,
    )


if __name__ == "__main__":
    main()
