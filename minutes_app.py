import hmac
import streamlit as st
from mom_app import render_transcript_app
from mom_live import render_live_app

# 1. Page Setup (Only called once here in the main launcher)
st.set_page_config(page_title="Minutes App", page_icon="📝", layout="wide")

# 2. Shared Password Gate
def check_password():
    if st.session_state.get("password_correct", False):
        return True

    st.title("🔒 Minutes App Login")
    password_input = st.text_input("Enter password to access the Minutes Suite", type="password")

    if st.button("Login", type="primary"):
        if hmac.compare_digest(password_input, st.secrets["APP_PASSWORD"]):
            st.session_state["password_correct"] = True
            st.rerun()
        else:
            st.error("Incorrect password. Please try again.")
    return False

if not check_password():
    st.stop()

# 3. Top Requirement Selector
st.sidebar.markdown("### 🧭 Navigation")
selected_app = st.radio(
    "Select Requirement:",
    [
        "📄 Transcript to Minutes (Upload File)",
        "🎙️ Live Mic & Speaker Recorder (Auto-Minutes)",
    ],
    horizontal=True,
)
st.divider()

# 4. Route to the Selected App
if selected_app == "📄 Transcript to Minutes (Upload File)":
    render_transcript_app()
else:
    render_live_app()
