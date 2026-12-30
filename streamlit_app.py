"""Streamlit Community Cloud entry point.

Streamlit Cloud runs a file named `streamlit_app.py` by default, so this file
just runs the real app in customer_support_agent.py.
"""

import runpy
from pathlib import Path

runpy.run_path(
    str(Path(__file__).with_name("customer_support_agent.py")), run_name="__main__"
)
