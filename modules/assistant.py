import streamlit as st
import os


def get_response(query: str, context: dict = None) -> str:
    """
    Call OpenAI GPT with KAVACH-BLR system context.
    Falls back to rule-based response if API key not set.
    context: optional dict with live system data (counts, risk, violations, etc.)
    """
    api_key = st.secrets.get("OPENAI_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")

    system_prompt = _build_system_prompt(context)

    if api_key:
        return _call_openai(api_key, system_prompt, query)
    else:
        return _rule_based(query, context)


def _build_system_prompt(context: dict) -> str:
    base = """You are KAVACH-BLR, an AI traffic and crowd intelligence assistant deployed in 
Basavanagudi and Banashankari, South Bangalore. You monitor:
- Dodda Ganapathi Temple (Bull Temple Road) crowd and parking
- Banashankari Temple (Kanakapura Road) traffic
- Gandhi Bazar area pedestrian flow
- Parking lots at Basavanagudi, Gandhi Bazar, Lalbagh West Gate, Banashankari Bus Stand

You respond in concise, actionable English (with optional Kannada phrases).
Always suggest specific local roads and alternative routes.
Key routes: Bull Temple Rd, Kanakapura Rd, Sajjan Rao Circle, Krishna Rao Park, 
DVG Road, NR Road, Hosur Rd.
"""
    if context:
        base += f"""
Current Live Data:
- Entry zone count: {context.get('entry', 'N/A')}
- Sanctum zone count: {context.get('sanctum', 'N/A')} (max safe: 15)
- Exit zone count: {context.get('exit', 'N/A')}
- Risk score: {context.get('risk', 'N/A')} (0=safe, 1=critical)
- Parking available: {context.get('parking', 'N/A')} / 40 slots
- Active violations today: {context.get('violations', 'N/A')}
- Emergency corridor: {'ACTIVE' if context.get('emergency') else 'IDLE'}
"""
    return base


def _call_openai(api_key: str, system_prompt: str, query: str) -> str:
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": query}
            ],
            max_tokens=220,
            temperature=0.5,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"[OpenAI error: {e}] — " + _rule_based(query, None)


def _rule_based(query: str, context: dict) -> str:
    q = query.lower()
    c = context or {}
    if any(w in q for w in ["park", "slot", "space"]):
        avail = c.get("parking", 14)
        return (f"Parking Lot A (Basavanagudi): {avail} slots free. "
                "Nearby: Gandhi Bazar Market (0.4 km, ~22 free), "
                "Lalbagh West Gate (0.8 km, ~6 free), "
                "Banashankari Bus Stand (1.2 km, ~38 free via Kanakapura Rd).")
    if any(w in q for w in ["crowd", "sanctum", "entry", "gate", "people"]):
        s = c.get("sanctum", "?")
        return (f"Entry zone: {c.get('entry','?')} people. Sanctum: {s}/15 max. "
                + ("⚠ HOLD ENTRY — redirect via Gate C." if isinstance(s, int) and s > 15
                   else "All zones within safe capacity."))
    if any(w in q for w in ["emergency", "ambulance", "corridor"]):
        return ("🚑 Green Corridor status: " +
                ("ACTIVE — all signals on Kanakapura Rd cleared." if c.get("emergency")
                 else "IDLE — no emergency vehicles detected."))
    if any(w in q for w in ["violation", "fine", "ticket", "challan"]):
        v = c.get("violations", "?")
        return (f"Today's violations: {v}. Common: No Parking in Red Zone (₹500), "
                "Wrong Way at Sanctum exit (₹1000). Auto-fines issued after 10s in Red Zone.")
    if any(w in q for w in ["route", "alternate", "avoid", "bull temple", "traffic"]):
        return ("Avoid Bull Temple Rd (HIGH congestion). Best alternatives: "
                "1) Krishna Rao Park route — 8 min, clear. "
                "2) Sajjan Rao Circle — 11 min, moderate. "
                "3) DVG Road via NR Road — 14 min, clear.")
    if any(w in q for w in ["risk", "score", "danger", "critical"]):
        risk = c.get("risk", 0.76)
        lvl = "CRITICAL" if risk > 0.8 else "MODERATE" if risk > 0.6 else "LOW"
        return (f"Current risk score: {risk} ({lvl}). "
                + ("Recommend immediate diversion — send push notification." if risk > 0.8
                   else "Monitor sanctum zone. No immediate action required."))
    return ("I can help with: parking availability, crowd zone status, violations, "
            "emergency routing, and risk scores for Basavanagudi/Banashankari. "
            "ಏನು ಸಹಾಯ ಮಾಡಲಿ? (How can I help?)")
