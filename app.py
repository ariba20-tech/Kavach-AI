"""
KAVACH-BLR — Smart Traffic & Crowd Intelligence
Basavanagudi / Banashankari, South Bangalore
Run: streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import logging
import time
import os
import threading

# ---- Suppress YOLO logs ----
logging.getLogger("ultralytics").setLevel(logging.WARNING)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

st.set_page_config(
    page_title="KAVACH-BLR",
    page_icon="🛡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Custom CSS ----
st.markdown("""
<style>
/* Dark base */
[data-testid="stAppViewContainer"] { background: #0b0d14; }
[data-testid="stSidebar"] { background: #111420; border-right: 1px solid #ffffff15; }
.stTabs [data-baseweb="tab-list"] { background: #111420; border-radius: 10px; padding: 4px; }
.stTabs [data-baseweb="tab"] { color: #64748b; font-weight: 600; border-radius: 8px; }
.stTabs [aria-selected="true"] { background: #f97316 !important; color: white !important; }
div[data-testid="metric-container"] {
    background: #13172080;
    border: 1px solid #ffffff15;
    border-radius: 12px;
    padding: 12px 16px;
}
.stButton > button {
    border-radius: 10px;
    font-weight: 700;
    border: 1px solid #ffffff22;
    background: #1e293b;
    color: #f1f5f9;
    transition: all 0.15s;
}
.stButton > button:hover { background: #f97316; color: white; border-color: #f97316; }
.stAlert { border-radius: 10px; }
h1, h2, h3 { color: #f1f5f9 !important; }
</style>
""", unsafe_allow_html=True)

# ================================================================
# LAZY IMPORTS — only import heavy libs after page loads
# ================================================================
@st.cache_resource(show_spinner="Loading AI model…")
def load_yolo():
    from ultralytics import YOLO
    model_path = "yolov8n.pt"
    return YOLO(model_path)

# ================================================================
# SESSION STATE INIT
# ================================================================
DEFAULTS = {
    "run":           False,
    "violations":    [],
    "timers":        {},
    "history":       [],
    "spoken":        set(),
    "parking_occ":   26,
    "parking_total": 40,
    "risk":          0.62,
    "emergency":     False,
    "counts":        {"Entry": 0, "Sanctum": 0, "Exit": 0},
    "chat_history":  [],
    "openai_key":    "",
    "heatmap_mode":  False,
    "cam_index":     0,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ================================================================
# VOICE (best-effort — pyttsx3 may not work in all envs)
# ================================================================
def speak(text: str):
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", 165)
        engine.say(text)
        engine.runAndWait()
    except Exception:
        pass  # Silent fail — voice is enhancement only

# ================================================================
# SIDEBAR
# ================================================================
with st.sidebar:
    st.markdown("## 🛡 KAVACH-BLR")
    st.caption("South Bangalore Smart Traffic AI")
    st.divider()

    # Camera controls
    st.subheader("📷 Camera")
    cam_idx = st.selectbox("Camera Index", [0, 1, 2], index=0)
    st.session_state.cam_index = cam_idx

    col_a, col_b = st.columns(2)
    if col_a.button("▶ Start", use_container_width=True):
        st.session_state.run = True
    if col_b.button("⏹ Stop", use_container_width=True):
        st.session_state.run = False

    st.session_state.heatmap_mode = st.toggle("🌡 Heatmap Overlay", value=st.session_state.heatmap_mode)

    st.divider()
    st.subheader("🤖 OpenAI API Key")
    key_input = st.text_input(
        "Paste your key", type="password",
        value=st.session_state.openai_key,
        placeholder="sk-proj-..."
    )
    if key_input:
        st.session_state.openai_key = key_input
        os.environ["OPENAI_API_KEY"] = key_input
        st.success("Key saved ✓", icon="🔑")

    st.divider()
    st.subheader("🅿 Parking (Manual)")
    p_col1, p_col2 = st.columns(2)
    if p_col1.button("Car In", use_container_width=True):
        if st.session_state.parking_occ < st.session_state.parking_total:
            st.session_state.parking_occ += 1
    if p_col2.button("Car Out", use_container_width=True):
        if st.session_state.parking_occ > 0:
            st.session_state.parking_occ -= 1

    free = st.session_state.parking_total - st.session_state.parking_occ
    pct = st.session_state.parking_occ / st.session_state.parking_total
    st.metric("Free Slots", free)
    st.progress(pct, text=f"{int(pct*100)}% full")

    st.divider()
    if st.button("🗑 Clear Violations", use_container_width=True):
        st.session_state.violations = []
        st.session_state.timers = {}
    if st.button("🔄 Reset All Data", use_container_width=True):
        for k, v in DEFAULTS.items():
            st.session_state[k] = v if not callable(v) else v()
        st.rerun()

# ================================================================
# HEADER
# ================================================================
hcol1, hcol2, hcol3, hcol4, hcol5 = st.columns(5)
free_slots = st.session_state.parking_total - st.session_state.parking_occ
hcol1.metric("🔴 Risk Score", f"{st.session_state.risk:.2f}",
             "↑ High" if st.session_state.risk > 0.8 else "Normal")
hcol2.metric("👥 Sanctum", st.session_state.counts["Sanctum"],
             "HOLD" if st.session_state.counts["Sanctum"] > 10 else "OK")
hcol3.metric("🅿 Parking", f"{free_slots}/40",
             "FULL" if free_slots == 0 else f"{free_slots} free")
hcol4.metric("🚓 Violations", len(st.session_state.violations))
hcol5.metric("🚑 Corridor",
             "🟢 ACTIVE" if st.session_state.emergency else "⚪ IDLE")

# ================================================================
# MAIN TABS
# ================================================================
tab_live, tab_crowd, tab_parking, tab_violations, tab_map, tab_assistant = st.tabs([
    "📡 Live Feed",
    "👥 Crowd Detection",
    "🅿 Parking",
    "🚓 Violations",
    "🗺 Map & Heatmap",
    "🤖 Assistant",
])


# ================================================================
# ===  TAB 1: LIVE FEED  =========================================
# ================================================================
with tab_live:
    st.subheader("Live Camera Feed — AI Detection")

    info_cols = st.columns(3)
    entry_met  = info_cols[0].empty()
    sanctum_met= info_cols[1].empty()
    exit_met   = info_cols[2].empty()

    alert_box       = st.empty()
    frame_holder    = st.empty()
    fps_holder      = st.empty()

    if not st.session_state.run:
        st.info("▶ Click **Start** in the sidebar to begin live detection.")
        st.image("https://placehold.co/800x480/0b0d14/444?text=Camera+Feed+Offline",
                 use_container_width=True)
    else:
        from modules.crowd      import detect_crowd, build_heatmap
        from modules.emergency  import detect_emergency
        from modules.violations import detect_violations

        # Zone definitions (for 640x480 base, scaled inside modules)
        zones = {
            "Entry":   (10,  10, 200, 460),
            "Sanctum": (220, 10, 420, 460),
            "Exit":    (440, 10, 630, 460),
        }
        red_zone = (220, 260, 420, 460)  # lower half of sanctum = no-parking

        model = load_yolo()
        cap   = cv2.VideoCapture(st.session_state.cam_index)

        if not cap.isOpened():
            alert_box.error("❌ Camera not accessible. Check camera index in sidebar.")
            st.stop()

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 20)

        prev_time = time.time()

        while st.session_state.run:
            ret, frame = cap.read()
            if not ret:
                alert_box.error("⚠ Frame capture failed. Check camera.")
                break

            # ---- Run YOLO ----
            results = model.predict(frame, verbose=False, conf=0.35)

            # ---- Crowd detection ----
            frame, counts = detect_crowd(frame, results, zones)
            st.session_state.counts = counts

            # ---- Heatmap overlay ----
            if st.session_state.heatmap_mode:
                frame = build_heatmap(frame, results)

            # ---- Emergency detection ----
            frame, emergency = detect_emergency(frame, results)
            st.session_state.emergency = emergency

            # ---- Violation detection ----
            frame, st.session_state.violations = detect_violations(
                frame, results, red_zone,
                st.session_state.timers,
                st.session_state.violations,
            )

            # ---- FPS overlay ----
            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 0.001)
            prev_time = curr_time
            cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 100, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

            # ---- Risk score (linear regression) ----
            history = st.session_state.history
            total_count = counts["Entry"] + counts["Sanctum"]
            history.append({"time": time.strftime("%H:%M:%S"),
                             "entry": counts["Entry"],
                             "sanctum": counts["Sanctum"],
                             "exit": counts["Exit"],
                             "total": total_count,
                             "violations": len(st.session_state.violations)})
            if len(history) > 120:
                history.pop(0)

            # Risk = (current + predicted_growth) / max_capacity
            if len(history) >= 2:
                growth = history[-1]["total"] - history[-2]["total"]
            else:
                growth = 0
            max_cap = 50
            risk = min(1.0, max(0.0, (total_count + max(0, growth)) / max_cap))
            st.session_state.risk = round(risk, 2)

            # ---- Update metrics ----
            entry_met.metric("Entry Zone",   counts["Entry"])
            sanctum_met.metric("Sanctum",    counts["Sanctum"],
                               "⚠ HOLD" if counts["Sanctum"] > 10 else "✓ OK")
            exit_met.metric("Exit Zone",     counts["Exit"])

            # ---- Alerts ----
            if emergency:
                alert_box.error("🚑 EMERGENCY VEHICLE DETECTED — GREEN CORRIDOR ACTIVE")
                if "emergency" not in st.session_state.spoken:
                    speak("Emergency vehicle detected. Green corridor activated.")
                    st.session_state.spoken.add("emergency")
            elif counts["Sanctum"] > 10:
                alert_box.warning(
                    f"🚫 SANCTUM OVERLOAD ({counts['Sanctum']}/15) — HOLD ENTRY AT GATE A")
                speak("Sanctum is full. Please hold entry at Gate A.")
                st.session_state.spoken.discard("emergency")
            else:
                alert_box.success("✅ All Zones Normal — System Operating")
                st.session_state.spoken.clear()

            # ---- Display frame ----
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_holder.image(frame_rgb, use_container_width=True, caption="Live YOLO Detection")
            fps_holder.caption(f"FPS: {fps:.1f} | Frame: {frame.shape[1]}×{frame.shape[0]}")

        cap.release()
        alert_box.info("⏹ Camera stopped.")


# ================================================================
# === TAB 2: CROWD DETECTION =====================================
# ================================================================
with tab_crowd:
    st.subheader("👥 Zone Crowd Analysis")

    c1, c2, c3 = st.columns(3)
    cnt = st.session_state.counts
    c1.metric("Entry Zone",   cnt["Entry"],   delta="people")
    c2.metric("Sanctum Zone", cnt["Sanctum"],
              delta="OVERCROWDED" if cnt["Sanctum"] > 10 else "Safe",
              delta_color="inverse" if cnt["Sanctum"] > 10 else "normal")
    c3.metric("Exit Zone",    cnt["Exit"],    delta="people")

    # Zone capacity bars
    st.markdown("#### Zone Density")
    max_vals = {"Entry": 40, "Sanctum": 15, "Exit": 30}
    for zone, max_v in max_vals.items():
        pct = min(1.0, cnt[zone] / max_v)
        color = "🔴" if pct > 0.8 else "🟡" if pct > 0.5 else "🟢"
        st.markdown(f"**{color} {zone}** — {cnt[zone]} / {max_v}")
        st.progress(pct)

    if cnt["Sanctum"] > 10:
        st.error("🚫 SANCTUM FULL — Issue 'Hold Entry' command to Gate A operators")
        if st.button("📢 Announce: Sanctum Full (Voice Alert)"):
            speak("Attention. Sanctum is full. Please hold entry at Gate A. "
                  "Devotees at Gate A, please wait. Use Gate C as alternate entry.")
            st.success("Voice alert broadcast!")

    st.divider()
    st.markdown("#### Crowd History (Live)")
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history[-60:])
        chart_data = df.set_index("time")[["entry", "sanctum", "exit"]]
        st.line_chart(chart_data, color=["#22c55e", "#ef4444", "#3b82f6"])
    else:
        st.info("No data yet — start the camera feed.")

    st.divider()
    st.markdown("#### AI Prediction (Next 10 min)")
    hist = st.session_state.history
    if len(hist) >= 2:
        growth = hist[-1]["total"] - hist[-2]["total"]
        predicted = max(0, hist[-1]["total"] + growth * 2)
        pred_risk = min(1.0, predicted / 50)
        p1, p2, p3 = st.columns(3)
        p1.metric("Predicted Count", int(predicted))
        p2.metric("Growth Rate",     f"{growth:+d}/5min")
        p3.metric("Predicted Risk",  f"{pred_risk:.2f}",
                  delta="⚠ Divert!" if pred_risk > 0.8 else "Manageable")
        if pred_risk > 0.8:
            st.error(f"⚠ AI Alert: In 10 min, crowd may reach {int(predicted)} "
                     f"(Risk {pred_risk:.2f}). Recommend: Activate Parking B redirect.")
    else:
        st.info("Start camera to see predictions.")

    st.divider()
    col_ann1, col_ann2 = st.columns(2)
    if col_ann1.button("🔊 Announce: Vidyarthi Bhavan Crowded"):
        speak("Vidyarthi Bhavan praveshadwara tumidide. "
              "Please use Krishna Rao Park alternate route.")
        st.success("Announced!")
    if col_ann2.button("🗺 Announce: Use Krishna Rao Park Route"):
        speak("Attention. Alternate route via Krishna Rao Park is now active. "
              "Estimated 8 minutes. Parking available at Gandhi Bazar with 22 free slots.")
        st.success("Route announced!")


# ================================================================
# === TAB 3: PARKING =============================================
# ================================================================
with tab_parking:
    st.subheader("🅿 Smart Parking — Basavanagudi Area")

    free   = st.session_state.parking_total - st.session_state.parking_occ
    pct    = st.session_state.parking_occ / st.session_state.parking_total

    pa, pb, pc = st.columns(3)
    pa.metric("Free Slots",    free)
    pb.metric("Occupied",      st.session_state.parking_occ)
    pc.metric("Capacity",      f"{int(pct*100)}% full",
              delta="FULL" if free == 0 else "Available",
              delta_color="inverse" if free == 0 else "normal")

    st.progress(pct, text=f"Lot A — {int(pct*100)}% occupied")

    if free == 0:
        st.error("🚫 Lot A FULL — Redirect to Gandhi Bazar (0.4 km) or Banashankari Bus Stand")
    elif free < 5:
        st.warning(f"⚠ Only {free} slots left — alert drivers approaching Lot A")

    st.markdown("#### Visual Slot Map — Lot A")
    # Build 8×5 grid
    slot_html = '<div style="display:grid;grid-template-columns:repeat(8,1fr);gap:5px;margin:10px 0;">'
    for i in range(st.session_state.parking_total):
        if i < st.session_state.parking_occ:
            slot_html += f'<div style="background:#ef444422;border:1px solid #ef444455;border-radius:5px;padding:6px;text-align:center;font-size:10px;color:#ef4444;font-family:monospace;">✕<br>{i+1:02d}</div>'
        elif i < st.session_state.parking_occ + 3:
            slot_html += f'<div style="background:#3b82f622;border:1px solid #3b82f655;border-radius:5px;padding:6px;text-align:center;font-size:10px;color:#3b82f6;font-family:monospace;">R<br>{i+1:02d}</div>'
        else:
            slot_html += f'<div style="background:#22c55e22;border:1px solid #22c55e55;border-radius:5px;padding:6px;text-align:center;font-size:10px;color:#22c55e;font-family:monospace;">P<br>{i+1:02d}</div>'
    slot_html += '</div><div style="font-size:11px;color:#64748b;">🟢 Free &nbsp; 🔴 Occupied &nbsp; 🔵 Reserved (disabled/VIP)</div>'
    st.markdown(slot_html, unsafe_allow_html=True)

    st.divider()
    st.markdown("#### Nearby Parking Lots")
    nearby = pd.DataFrame([
        {"Lot": "Gandhi Bazar Market",    "Distance": "0.4 km", "Via": "KR Road",       "Free": 22, "Status": "🟢 Open"},
        {"Lot": "Lalbagh West Gate",       "Distance": "0.8 km", "Via": "Sajjan Rao",    "Free": 6,  "Status": "🟡 Limited"},
        {"Lot": "Banashankari Bus Stand",  "Distance": "1.2 km", "Via": "Kanakapura Rd", "Free": 38, "Status": "🟢 Open"},
        {"Lot": "DVG Road Municipal",      "Distance": "0.6 km", "Via": "NR Road",       "Free": 14, "Status": "🟢 Open"},
        {"Lot": "Minerva Circle Lot",      "Distance": "1.0 km", "Via": "Bull Temple Rd","Free": 0,  "Status": "🔴 Full"},
    ])
    st.dataframe(nearby, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Manual Gate Control")
    g1, g2 = st.columns(2)
    if g1.button("🚗 Car Entered (+1)", use_container_width=True):
        if st.session_state.parking_occ < st.session_state.parking_total:
            st.session_state.parking_occ += 1
            st.rerun()
    if g2.button("← Car Exited (-1)", use_container_width=True):
        if st.session_state.parking_occ > 0:
            st.session_state.parking_occ -= 1
            st.rerun()


# ================================================================
# === TAB 4: VIOLATIONS ==========================================
# ================================================================
with tab_violations:
    st.subheader("🚓 Traffic Violations — Live Enforcement")

    viols = st.session_state.violations
    unpaid = [v for v in viols if v.get("status") == "UNPAID"]
    paid   = [v for v in viols if v.get("status") == "PAID"]
    total_fine = sum(v.get("fine_inr", 0) for v in viols)

    va, vb, vc, vd = st.columns(4)
    va.metric("Total Violations", len(viols))
    vb.metric("Unpaid Fines",     len(unpaid),  delta_color="inverse")
    vc.metric("Total Fine Value", f"₹{total_fine:,}")
    vd.metric("Resolved",         len(paid))

    if viols:
        display = [{
            "Fine ID":   v.get("fine_id", "—"),
            "Plate":     v.get("plate", "—"),
            "Violation": v.get("type", "—"),
            "Zone":      v.get("zone", "—"),
            "Fine (₹)":  v.get("fine_inr", 0),
            "Status":    v.get("status", "—"),
            "Time":      v.get("time", "—"),
        } for v in reversed(viols)]
        df_viols = pd.DataFrame(display)
        st.dataframe(df_viols, use_container_width=True, hide_index=True)

        st.markdown("#### Mark as Paid")
        unpaid_ids = [v["fine_id"] for v in viols if v.get("status") == "UNPAID" and "fine_id" in v]
        if unpaid_ids:
            selected = st.selectbox("Select Fine ID", unpaid_ids)
            if st.button("✅ Mark Paid (Mock Payment)", use_container_width=True):
                for v in st.session_state.violations:
                    if v.get("fine_id") == selected:
                        v["status"] = "PAID"
                st.success(f"Fine {selected} marked as PAID")
                st.rerun()
    else:
        st.info("No violations detected yet. Start the camera feed.")

    st.divider()
    st.markdown("#### Revenue Projection")
    if len(viols) > 0:
        avg_fine = total_fine / len(viols) if viols else 650
        daily = len(viols)
        monthly = daily * 30 * avg_fine
        r1, r2, r3 = st.columns(3)
        r1.metric("Avg Fine",         f"₹{avg_fine:,.0f}")
        r2.metric("Daily Revenue",    f"₹{total_fine:,}")
        r3.metric("Projected Monthly",f"₹{monthly:,.0f}")

    st.markdown("#### Violation Type Breakdown")
    if viols:
        type_counts = {}
        for v in viols:
            t = v.get("type", "Unknown")
            type_counts[t] = type_counts.get(t, 0) + 1
        st.bar_chart(type_counts)


# ================================================================
# === TAB 5: MAP & HEATMAP =======================================
# ================================================================
with tab_map:
    st.subheader("🗺 South Bangalore — Live Traffic & Heatmap")

    try:
        import folium
        from streamlit_folium import st_folium
        from folium.plugins import HeatMap

        # Map centered on Basavanagudi
        m = folium.Map(
            location=[12.9416, 77.5733],
            zoom_start=14,
            tiles="CartoDB dark_matter",
        )

        # ---- Heatmap data (simulated + live counts) ----
        cnt = st.session_state.counts
        base_heat = [
            # [lat, lng, intensity]
            [12.9416, 77.5733, 0.9],   # Dodda Ganapathi (Bull Temple)
            [12.9260, 77.5490, 0.7],   # Banashankari Temple
            [12.9490, 77.5750, 0.5],   # Gandhi Bazar
            [12.9380, 77.5660, 0.4],   # Krishna Rao Park area
            [12.9440, 77.5700, 0.6],   # Sajjan Rao Circle
            [12.9300, 77.5550, 0.3],   # DVG Road
            [12.9350, 77.5810, 0.5],   # Lalbagh West Gate
            [12.9200, 77.5600, 0.4],   # Kanakapura Road stretch
        ]

        # Boost intensity based on live sanctum count
        live_boost = min(1.0, cnt["Sanctum"] / 15)
        base_heat[0][2] = min(1.0, base_heat[0][2] + live_boost * 0.5)

        HeatMap(
            base_heat,
            radius=35,
            blur=25,
            max_zoom=16,
            gradient={0.2: "#22c55e", 0.5: "#eab308", 0.8: "#f97316", 1.0: "#ef4444"},
        ).add_to(m)

        # ---- Markers ----
        # Temples
        folium.Marker(
            [12.9416, 77.5733],
            popup=folium.Popup(
                f"<b>Dodda Ganapathi Temple</b><br>Sanctum: {cnt['Sanctum']}/15<br>"
                f"Entry: {cnt['Entry']} | Exit: {cnt['Exit']}", max_width=200),
            tooltip="⛪ Dodda Ganapathi",
            icon=folium.Icon(color="red", icon="home", prefix="fa"),
        ).add_to(m)

        folium.Marker(
            [12.9260, 77.5490],
            popup="<b>Banashankari Temple</b><br>Kanakapura Road",
            tooltip="🛕 Banashankari Temple",
            icon=folium.Icon(color="purple", icon="home", prefix="fa"),
        ).add_to(m)

        # Parking lots
        parking_pts = [
            ([12.9490, 77.5750], "Gandhi Bazar Market", "~22 free", "green"),
            ([12.9350, 77.5810], "Lalbagh West Gate",   "~6 free",  "orange"),
            ([12.9200, 77.5600], "Banashankari Bus Stand","~38 free","green"),
            ([12.9300, 77.5550], "DVG Road Municipal",  "~14 free", "blue"),
            ([12.9440, 77.5700], "Lot A — Basavanagudi",
             f"{st.session_state.parking_total - st.session_state.parking_occ} free",
             "red" if (st.session_state.parking_total - st.session_state.parking_occ) < 5 else "green"),
        ]
        for (loc, name, avail, col) in parking_pts:
            folium.Marker(
                loc,
                popup=f"<b>🅿 {name}</b><br>{avail}",
                tooltip=f"P: {name} ({avail})",
                icon=folium.Icon(color=col, icon="car", prefix="fa"),
            ).add_to(m)

        # ---- Road segments (congestion lines) ----
        folium.PolyLine(
            [[12.9416, 77.5733], [12.9440, 77.5700], [12.9490, 77.5750]],
            color="#ef4444", weight=5, opacity=0.7,
            tooltip="Bull Temple Road — HIGH congestion"
        ).add_to(m)

        folium.PolyLine(
            [[12.9260, 77.5490], [12.9300, 77.5550], [12.9350, 77.5660]],
            color="#eab308", weight=4, opacity=0.7,
            tooltip="Kanakapura Road — MODERATE"
        ).add_to(m)

        folium.PolyLine(
            [[12.9380, 77.5660], [12.9416, 77.5733]],
            color="#22c55e", weight=4, opacity=0.8,
            tooltip="Krishna Rao Park Alt Route — CLEAR"
        ).add_to(m)

        # Emergency route
        if st.session_state.emergency:
            folium.PolyLine(
                [[12.9260, 77.5490], [12.9300, 77.5550],
                 [12.9380, 77.5660], [12.9416, 77.5733]],
                color="#22c55e", weight=6, opacity=1.0,
                dash_array="10",
                tooltip="🚑 EMERGENCY GREEN CORRIDOR"
            ).add_to(m)

        # Legend
        legend_html = """
        <div style="position:fixed;bottom:30px;left:30px;z-index:1000;
                    background:#111;border:1px solid #333;border-radius:8px;
                    padding:10px;font-size:12px;color:#ccc;">
            <b style="color:#f97316;">KAVACH-BLR Legend</b><br>
            <span style="color:#ef4444;">██</span> High Congestion<br>
            <span style="color:#eab308;">██</span> Moderate<br>
            <span style="color:#22c55e;">██</span> Clear / Alt Route<br>
            🏠 Temple &nbsp; 🚗 Parking
        </div>
        """
        m.get_root().html.add_child(folium.Element(legend_html))

        st_folium(m, width="100%", height=550, returned_objects=[])

    except ImportError:
        st.warning("Install `folium` and `streamlit-folium` for interactive map: "
                   "`pip install folium streamlit-folium`")
        st.image("https://placehold.co/800x500/0b0d14/333?text=Map+Loading...",
                 use_container_width=True)

    st.divider()
    st.markdown("#### Road Status")
    road_data = pd.DataFrame([
        {"Road":           "Bull Temple Road",    "Status": "🔴 HIGH",    "ETA": "24 min", "Alt": "Krishna Rao Park"},
        {"Road":           "Kanakapura Road",     "Status": "🟡 MODERATE","ETA": "12 min", "Alt": "Sajjan Rao Circle"},
        {"Road":           "Krishna Rao Park Rd", "Status": "🟢 CLEAR",   "ETA": "8 min",  "Alt": "—"},
        {"Road":           "DVG Road",            "Status": "🟢 CLEAR",   "ETA": "6 min",  "Alt": "—"},
        {"Road":           "NR Road",             "Status": "🟡 MODERATE","ETA": "10 min", "Alt": "DVG Road"},
        {"Road":           "Sajjan Rao Circle",   "Status": "🟡 MODERATE","ETA": "11 min", "Alt": "—"},
    ])
    st.dataframe(road_data, use_container_width=True, hide_index=True)


# ================================================================
# === TAB 6: ASSISTANT ===========================================
# ================================================================
with tab_assistant:
    st.subheader("🤖 KAVACH Smart Assistant")

    # Show GPT vs rule-based status
    if st.session_state.openai_key:
        st.success("🟢 GPT-4o-mini connected — Full AI responses active", icon="🤖")
    else:
        st.warning("⚠ No OpenAI key — using rule-based responses. "
                   "Add your key in the sidebar.", icon="🔑")

    # Chat display
    chat_container = st.container(height=380)
    with chat_container:
        if not st.session_state.chat_history:
            st.markdown(
                "**KAVACH:** ನಮಸ್ಕಾರ! I'm your KAVACH assistant. "
                "Ask me about traffic, parking, crowd levels, violations, or emergency routing "
                "in Basavanagudi and Banashankari. How can I help? 🛡"
            )
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"**You:** {msg['content']}")
            else:
                st.markdown(f"**KAVACH:** {msg['content']}")

    # Input
    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_input("Ask KAVACH...",
                                   placeholder="Where is parking? Is sanctum crowded?",
                                   label_visibility="collapsed")
        submitted = st.form_submit_button("Send ↗", use_container_width=True)

    if submitted and user_input.strip():
        # Build context dict with live state
        context = {
            "entry":      st.session_state.counts["Entry"],
            "sanctum":    st.session_state.counts["Sanctum"],
            "exit":       st.session_state.counts["Exit"],
            "risk":       st.session_state.risk,
            "parking":    st.session_state.parking_total - st.session_state.parking_occ,
            "violations": len(st.session_state.violations),
            "emergency":  st.session_state.emergency,
        }
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        with st.spinner("KAVACH is thinking…"):
            from modules.assistant import get_response
            response = get_response(user_input, context)

        st.session_state.chat_history.append({"role": "assistant", "content": response})
        speak(response)
        st.rerun()

    st.divider()
    st.markdown("#### Quick Queries")
    quick_cols = st.columns(3)
    quick_qs = [
        ("🅿 Parking near temple",       "Where is parking available near Dodda Ganapathi temple?"),
        ("👥 Crowd status now",           "What is the current crowd level at the sanctum?"),
        ("🚑 Emergency vehicle status",   "Is there an emergency vehicle detected?"),
        ("🗺 Alt route Bull Temple Rd",   "Suggest alternate route to avoid Bull Temple Road congestion."),
        ("⚠ Risk score explanation",      "What does the current risk score mean and what action should I take?"),
        ("🚓 Today's violations summary", "Give me a summary of today's traffic violations and fines."),
    ]
    for i, (label, query) in enumerate(quick_qs):
        col = quick_cols[i % 3]
        if col.button(label, use_container_width=True, key=f"qq_{i}"):
            context = {
                "entry": st.session_state.counts["Entry"],
                "sanctum": st.session_state.counts["Sanctum"],
                "exit": st.session_state.counts["Exit"],
                "risk": st.session_state.risk,
                "parking": st.session_state.parking_total - st.session_state.parking_occ,
                "violations": len(st.session_state.violations),
                "emergency": st.session_state.emergency,
            }
            st.session_state.chat_history.append({"role": "user", "content": query})
            from modules.assistant import get_response
            r = get_response(query, context)
            st.session_state.chat_history.append({"role": "assistant", "content": r})
            speak(r)
            st.rerun()

    if st.button("🗑 Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# ================================================================
# FOOTER
# ================================================================
st.divider()
st.caption("🛡 KAVACH-BLR v2.0 | Basavanagudi • Banashankari • South Bangalore | AI Traffic Intelligence")
