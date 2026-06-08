"""
KAVACH-BLR — Sacred Aarti Booking Page
Integrates with index.html and live crowd state
"""
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import time
import os

st.set_page_config(page_title="Sacred Aarti Booking", page_icon="🕉", layout="wide")

# ── Sync live crowd state from main app session ──────────────────
counts    = st.session_state.get("counts",  {"Entry": 0, "Sanctum": 0, "Exit": 0})
risk      = st.session_state.get("risk",    0.0)
emergency = st.session_state.get("emergency", False)

sanctum   = counts["Sanctum"]
if sanctum >= 15:
    crowd_status = "HIGH"
elif sanctum >= 8:
    crowd_status = "WARNING"
else:
    crowd_status = "NORMAL"

# ── Header ───────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0d0700; }
[data-testid="stSidebar"] { background: #150c02; }
h1,h2,h3 { color: #ffb347 !important; }
</style>
""", unsafe_allow_html=True)

col_back, col_title, col_status = st.columns([1, 4, 1])
with col_back:
    if st.button("← Back to Dashboard"):
        st.switch_page("app.py")
with col_title:
    st.markdown("## 🕉 Sacred Aarti Booking")
    st.caption("Basavanagudi · Banashankari · Powered by KAVACH-BLR AI")
with col_status:
    color = {"HIGH": "🔴", "WARNING": "🟡", "NORMAL": "🟢"}[crowd_status]
    st.metric(f"{color} Crowd", crowd_status, f"Sanctum: {sanctum}/15")

st.divider()

# ── KAVACH Live Crowd Banner ─────────────────────────────────────
if crowd_status == "HIGH":
    st.error(f"🚨 KAVACH AI: HIGH CROWD — {sanctum} people in sanctum. "
             "Slot capacity reduced to 2 per session to ensure devotee safety.")
elif crowd_status == "WARNING":
    st.warning(f"⚠️ KAVACH AI: Moderate crowd — {sanctum} people in sanctum. "
               "Book early, slots filling up.")
else:
    st.success(f"✅ KAVACH AI: Crowd levels normal — {sanctum} people in sanctum. "
               "All darshan slots available.")

# ── Metrics row ──────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
cap = 2 if crowd_status == "HIGH" else 4 if crowd_status == "WARNING" else 5
m1.metric("Slot Capacity",  f"{cap} / slot",   delta="AI-adjusted")
m2.metric("Entry Zone",     counts["Entry"],   "people")
m3.metric("Sanctum",        sanctum,           "HOLD" if sanctum > 10 else "Safe",
          delta_color="inverse" if sanctum > 10 else "normal")
m4.metric("Risk Score",     f"{risk:.2f}",
          "⚠ High" if risk > 0.8 else "Normal")

st.divider()

# ── Embed the HTML booking app ───────────────────────────────────
st.markdown("### Live Booking Interface")
st.caption("The booking page below connects directly to Supabase. "
           "Slot limits update automatically based on KAVACH crowd data above.")

# Read and inject live crowd data into the HTML
html_path = os.path.join(os.path.dirname(__file__), "index.html")
if os.path.exists(html_path):
    with open(html_path, "r") as f:
        html_content = f.read()

    # Inject live crowd status so the page starts with correct state
    inject_script = f"""
<script>
  // Injected by KAVACH Streamlit — override AI poll on load
  window.addEventListener('DOMContentLoaded', () => {{
    crowdStatus = "{crowd_status}";
    crowdCount  = {sanctum};
    aiConnected = true;
    updateCrowdUI();
  }});
</script>
"""
    html_content = html_content.replace("</body>", inject_script + "</body>")
    components.html(html_content, height=900, scrolling=True)
else:
    st.error("index.html not found. Make sure it's in the same folder as app.py.")

st.divider()

# ── Bookings Dashboard ───────────────────────────────────────────
st.markdown("### 📋 Today's Bookings")

try:
    from supabase import create_client
    SUPABASE_URL = "https://dclolbzepcgrmpqrwiql.supabase.co"
    SUPABASE_KEY = st.secrets.get("SUPABASE_KEY",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImRjbG9sYnplcGNncm1wcXJ3aXFsIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzQ0MTkwNTMsImV4cCI6MjA4OTk5NTA1M30.xFd1mnS1TFyR3shpS7L0_x6yK23cFqNeqtTD2cQ52V0")

    supa  = create_client(SUPABASE_URL, SUPABASE_KEY)
    resp  = supa.table("bookings").select("*").eq("status", "confirmed").execute()
    rows  = resp.data or []

    if rows:
        df = pd.DataFrame(rows)
        show_cols = [c for c in ["booking_id","name","phone","temple","slot","devotees",
                                  "crowd_status","status"] if c in df.columns]
        st.dataframe(df[show_cols], use_container_width=True, hide_index=True)

        ba, bb = st.columns(2)
        ba.metric("Total Bookings",   len(df))
        bb.metric("Total Devotees",   df["devotees"].sum() if "devotees" in df.columns else len(df))
    else:
        st.info("No bookings yet today.")

except Exception as e:
    st.info(f"Bookings dashboard unavailable: {e}")

st.caption("🛡 KAVACH-BLR · Sacred Aarti Booking · South Bangalore")
