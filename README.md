# 🛡 KAVACH-BLR — Smart Traffic & Crowd Intelligence
## South Bangalore (Basavanagudi / Banashankari)

---

## 📁 Project Structure

```
kavach/
├── app.py                    ← Main Streamlit app (run this)
├── requirements.txt          ← All dependencies
├── yolov8n.pt               ← YOLO model (place here)
├── .streamlit/
│   └── secrets.toml          ← Your API keys (never commit)
├── modules/
│   ├── crowd.py              ← Zone crowd detection + heatmap
│   ├── emergency.py          ← Ambulance / vehicle detection
│   ├── violations.py         ← Red zone fine system
│   ├── parking.py            ← Virtual gate counter
│   └── assistant.py          ← OpenAI GPT assistant
└── utils/
    └── model.py              ← YOLO loader (cached)
```

---

## ⚡ Quick Start

```bash
# 1. Clone / copy files
cd kavach/

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy yolov8n.pt into this folder
#    (already uploaded — place in kavach/)

# 4. Add your OpenAI API key to .streamlit/secrets.toml
#    OR paste it in the sidebar when the app is running

# 5. Run
streamlit run app.py
```

---

## 🔑 OpenAI API Key

**Option A (recommended):** Edit `.streamlit/secrets.toml`:
```toml
OPENAI_API_KEY = "sk-proj-your-new-key-here"
```

**Option B:** Paste it in the sidebar at runtime (not persisted).

> ⚠️ **Your previous key was exposed in chat. Revoke it at:**
> https://platform.openai.com/api-keys → Delete → Create New

---

## 📱 Features

| Tab | What it does |
|-----|-------------|
| 📡 Live Feed | YOLOv8 camera feed with zone overlays + heatmap |
| 👥 Crowd Detection | Entry/Sanctum/Exit zone counting + AI prediction |
| 🅿 Parking | Virtual gate counter + nearby lots map |
| 🚓 Violations | Red zone auto-fine + payment status |
| 🗺 Map & Heatmap | Folium map of South BLR with live crowd heatmap |
| 🤖 Assistant | GPT-4o-mini with live system context |

---

## 🐛 Common Fixes

| Problem | Fix |
|---------|-----|
| Camera not working | Change Camera Index in sidebar (try 1 or 2) |
| pyttsx3 error on Linux | `sudo apt-get install espeak` |
| folium not rendering | `pip install streamlit-folium --upgrade` |
| YOLO model missing | Place `yolov8n.pt` in the `kavach/` folder |
| OpenAI error | Check key validity + billing at platform.openai.com |

---

## 🚨 Ambulance Detection Note

YOLOv8n (COCO) does **not** have an `ambulance` class.  
Currently: **bus + truck** trigger emergency corridor (hackathon heuristic).  
For production: fine-tune on ambulance images from Open Images Dataset.

---

## 🕉 Sacred Aarti Booking (index.html)

A standalone mobile-responsive web app for booking darshan slots at:
- **Basavanagudi Temple** (Bull Temple Road)
- **Banashankari Temple** (Kanakapura Road)

### Features
- **KAVACH AI Integration** — slot capacity auto-adjusts based on live sanctum crowd count
  - NORMAL crowd → 5 bookings/slot
  - WARNING (8–14 people) → 4 bookings/slot  
  - HIGH (15+ people) → 2 bookings/slot + peak slots locked
- **Real-time Supabase** — all bookings stored and retrieved live
- **Voice confirmation** — Web Speech API announces booking in English/Kannada
- **Streamlit embed** — accessible via `pages/2_🕉_Aarti_Booking.py`

### Run standalone
Open `index.html` in any browser. It connects to Supabase automatically.
Make sure your Supabase `bookings` table has columns:
`name, phone, temple, slot, status, devotees, booking_id, crowd_status`

### Run via Streamlit (embedded)
```bash
streamlit run app.py
# Then navigate to "🕉 Aarti Booking" in the sidebar
```
