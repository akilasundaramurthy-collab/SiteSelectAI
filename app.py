"""Local Streamlit entry point. Provider selection cannot be changed from the browser."""
import streamlit as st

from siteselect.ui import main

st.set_page_config(page_title="SiteSelect AI · Study review", page_icon=":material/my_location:",
                   layout="wide", initial_sidebar_state="auto")
main()
