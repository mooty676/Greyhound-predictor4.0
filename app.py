
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, date
import hashlib

st.set_page_config(page_title="Greyhound Predictor (AU)", page_icon="🐕", layout="centered", initial_sidebar_state="expanded")

def seeded_rng(seed_str):
    h = int(hashlib.sha256(seed_str.encode()).hexdigest(), 16) % (2**32 - 1)
    rng = np.random.default_rng(h)
    return rng

AU_TRACKS = [
    "Wentworth Park (NSW)",
    "Sandown Park (VIC)",
    "The Meadows (VIC)",
    "Albion Park (QLD)",
    "Angle Park (SA)",
    "Cannington (WA)",
    "Hobart (TAS)",
    "Dapto (NSW)",
    "Ballarat (VIC)",
    "Geelong (VIC)",
]

TRACK_BASE_TIMES = {
    "Wentworth Park (NSW)": 29.80,
    "Sandown Park (VIC)": 29.40,
    "The Meadows (VIC)": 29.80,
    "Albion Park (QLD)": 30.00,
    "Angle Park (SA)": 30.10,
    "Cannington (WA)": 29.90,
    "Hobart (TAS)": 25.90,
    "Dapto (NSW)": 29.70,
    "Ballarat (VIC)": 25.10,
    "Geelong (VIC)": 25.60,
}

DOG_NAME_PIECES = [
    "Rocket","Flash","Storm","Shadow","Jet","Blaze","Ace","Dash","Bolt","Ranger","Velvet","Turbo","Nova",
    "Copper","Blue","Silver","Rapid","Lunar","Echo","Canyon","Tiger","Knight","Phantom","Whirl","Comet",
    "Fang","Vapor","Drift","Pulse","Sable","Rogue","Gyro","Vector","Neon","Magnet","Quartz","Onyx"
]

def make_dog_names(rng, n=8):
    names = set()
    while len(names) < n:
        a, b = rng.choice(DOG_NAME_PIECES, 2, replace=False)
        names.add(f"{a} {b}")
    return list(names)

def make_last_runs(rng, k=5):
    results = rng.integers(low=1, high=7, size=k)
    return "-".join(str(int(x)) for x in results)

def generate_schedule_for_date(day: date):
    rng = seeded_rng(f"sched-{day.isoformat()}")
    tracks = list(AU_TRACKS)
    rng.shuffle(tracks)
    tracks_today = tracks[:6]
    schedule = {}
    for t in tracks_today:
        start_hour = 18 + int(rng.integers(0, 2))
        start_min = int(rng.choice([10, 20, 30, 40, 50]))
        races = []
        num_races = int(rng.integers(10, 13))
        tm = datetime(day.year, day.month, day.day, start_hour, start_min)
        for i in range(1, num_races + 1):
            races.append({"race_no": i, "time": tm.strftime("%H:%M")})
            tm += timedelta(minutes=20)
        schedule[t] = races
    return schedule

def generate_racecard(day: date, track: str, race_no: int):
    rng = seeded_rng(f"racecard-{day.isoformat()}-{track}-{race_no}")
    n_runners = int(rng.integers(6, 9))
    dogs = make_dog_names(rng, n=n_runners)
    traps = list(range(1, n_runners + 1))
    rng.shuffle(traps)
    rows = []
    for i, name in enumerate(dogs):
        form = make_last_runs(rng, 5)
        early_speed = rng.normal(0, 1)
        strength = rng.normal(0, 1)
        box_bias = (8 - traps[i]) * 0.05
        rating = 0.9*strength + 1.1*early_speed + box_bias + (form.count("1") * 0.15)
        rows.append({"trap": traps[i], "name": name, "last_runs": form, "latent_rating": rating})
    df = pd.DataFrame(rows).sort_values("trap").reset_index(drop=True)
    return df

def predict_times_and_probs(day: date, track: str, race_no: int, df: pd.DataFrame):
    rng = seeded_rng(f"predict-{day.isoformat()}-{track}-{race_no}")
    base = TRACK_BASE_TIMES.get(track, 29.90)
    r = df["latent_rating"].to_numpy()
    r = (r - r.mean()) / (r.std() + 1e-6)
    spread = float(rng.uniform(0.35, 0.55))
    raw_times = base + (-r * spread) + rng.normal(0, 0.03, size=len(r))
    df = df.copy()
    df["pred_time"] = raw_times
    winner_time = float(df["pred_time"].min())
    df["margin_L"] = (df["pred_time"] - winner_time) / 0.07
    logits = r * 1.2
    exp = np.exp(logits - logits.max())
    probs = exp / (exp.sum() + 1e-9)
    df["win_prob"] = probs
    df["pred_time"] = df["pred_time"].map(lambda x: round(float(x), 3))
    df["margin_L"] = df["margin_L"].map(lambda x: round(float(x), 1))
    df["win_prob"] = df["win_prob"].map(lambda x: round(float(x), 3))
    df = df.sort_values("win_prob", ascending=False).reset_index(drop=True)
    return df

# Sidebar
st.sidebar.title("🐾 Race Browser (AU)")
today = date.today()
day_choice = st.sidebar.radio("Choose day", ["Today", "Tomorrow", "Custom"], index=0)
if day_choice == "Today":
    day = today
elif day_choice == "Tomorrow":
    day = today + timedelta(days=1)
else:
    day = st.sidebar.date_input("Pick a date", value=today)

schedule = generate_schedule_for_date(day)
tracks = list(schedule.keys())
track = st.sidebar.selectbox("Track", options=tracks, index=0 if tracks else None)

race_no = 1
if track:
    race_labels = [f"Race {r['race_no']} — {r['time']}" for r in schedule[track]]
    race_idx = st.sidebar.selectbox("Race", options=list(range(len(race_labels))), format_func=lambda i: race_labels[i] if race_labels else "N/A")
    race_no = schedule[track][race_idx]["race_no"]

# Main
st.title("🐕 Greyhound Predictor (AU Demo)")
st.caption("Mock live data with realistic outputs — swap for a real feed later.")

if not tracks:
    st.warning("No tracks available for the selected date (demo schedule). Try a different day.")
else:
    racecard = generate_racecard(day, track, race_no)
    preds = predict_times_and_probs(day, track, race_no, racecard)
    top = preds.iloc[0]
    st.success(f"🏆 Predicted Winner: **{top['name']}** (Box {int(top['trap'])}) — Time **{top['pred_time']}s**, Win Prob **{top['win_prob']:.0%}**")
    view = preds[["trap","name","last_runs","pred_time","margin_L","win_prob"]].rename(columns={
        "trap":"Box","name":"Dog","last_runs":"Last 5","pred_time":"Pred Time (s)","margin_L":"Margin (L)","win_prob":"Win Prob"
    })
    st.markdown("### Race Predictions")
    st.dataframe(view, use_container_width=True)
    st.markdown("### Win Probability")
    st.bar_chart(preds.set_index("name")["win_prob"])
    csv = view.to_csv(index=False)
    st.download_button("Download race predictions (CSV)", data=csv, file_name=f"{track.replace(' ','_')}_R{race_no}_{day.isoformat()}.csv", mime="text/csv")
    st.caption("Disclaimer: Demo only. Predictions are illustrative and not betting advice.")
