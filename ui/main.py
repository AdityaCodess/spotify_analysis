import streamlit as st
import sys
import os

# Ensure the src folder is accessible for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import your tabs
from ui.tabs import tab1_vibe, tab2_complex,tab3_curves,tab4_class,tab5_optim,tab6_time

st.set_page_config(page_title="Spotify Mental Health Analyzer", page_icon="🎧", layout="wide")

st.sidebar.title("Navigation")

# Define the tabs using the actual imported modules now
pages = {
    "Tab 1: The Vibe Check": tab1_vibe.run,
    "Tab 2: Complexity Engine": tab2_complex.run,
    "Tab 3: Curve Fitter": tab3_curves.run,
    "Tab 4: The Categorizer": tab4_class.run,
    "Tab 5: The Optimizer": tab5_optim.run,
    "Tab 6: The Timeline": tab6_time.run
}

selection = st.sidebar.radio("Go to", list(pages.keys()))
pages[selection]()