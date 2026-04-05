import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

# =========================
# LOAD DATA
# =========================
destinations = pd.read_csv("data/FINAL_DESTINATIONS.csv")
destinations = destinations.fillna("")
destinations = destinations.drop_duplicates().reset_index(drop=True)

# =========================
# NEARBY STATES
# =========================
NEARBY_STATES = {
    "maharashtra": ["goa", "karnataka", "gujarat", "madhya pradesh"],
    "karnataka": ["kerala", "tamil nadu", "goa"],
    "rajasthan": ["gujarat", "delhi", "madhya pradesh"]
}

# =========================
# FEATURES
# =========================
destinations["combined_features"] = (
    destinations["Type"] + " " +
    destinations["State"] + " " +
    destinations["BestTimeToVisit"] + " " +
    destinations["Activities"] + " " +
    destinations["IdealFor"]
)

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(destinations["combined_features"])
content_similarity = cosine_similarity(tfidf_matrix)

# =========================
# HELPERS
# =========================
def get_place_index(place):
    if not place:
        return None
    matches = destinations[destinations["Name"].str.lower().str.contains(place.lower())]
    return matches.index[0] if not matches.empty else None

def map_season_to_months(season):
    if not season:
        return []
    season = season.lower()
    if season == "winter": return ["nov","dec","jan","feb"]
    if season == "summer": return ["mar","apr","may","jun"]
    if season == "monsoon": return ["jul","aug","sep"]
    return [season]

def strict_type_match(row_type, user_type):
    return any(word in str(row_type).lower() for word in user_type.split())

# =========================
# CONTENT BASED
# =========================
def content_based(pt, ps, tm, group, lp):
    df = destinations.copy()
    df["score"] = 0.0

    if pt:
        df["score"] += df["Type"].apply(lambda x: strict_type_match(x, pt)).astype(int) * 1.5

    if ps:
        df["score"] += (df["State"].str.lower() == ps).astype(int) * 0.8

    if tm:
        months = map_season_to_months(tm)
        df["score"] += df["BestTimeToVisit"].apply(
            lambda x: any(m in str(x).lower() for m in months)
        ).astype(int) * 0.5

    if group:
        df["score"] += df["IdealFor"].apply(
            lambda x: group in str(x).lower()
        ).astype(int) * 1.2

    scaler = MinMaxScaler()
    df["PopularityNorm"] = scaler.fit_transform(df[["Popularity"]])
    df["score"] += df["PopularityNorm"] * 0.3

    if lp:
        idx = get_place_index(lp)
        if idx is not None:
            df["score"] += content_similarity[idx] * 0.4

    return df

# =========================
# HYBRID
# =========================
def hybrid_recommendation(pt, ps, tm, group, lp, top_n=5):

    df = content_based(pt, ps, tm, group, lp)

    if lp:
        df = df[~df["Name"].str.lower().str.contains(lp)]

    if pt:
        df = df[df["Type"].apply(lambda x: strict_type_match(x, pt))]

    if df.empty:
        return df

    if ps:
        state_df = df[df["State"].str.lower() == ps]

        if not state_df.empty:
            df = state_df
        else:
            nearby = NEARBY_STATES.get(ps, [])
            nearby_df = df[df["State"].str.lower().isin(nearby)]

            if not nearby_df.empty:
                df = nearby_df

    # REMOVE DUPLICATES
    df["Name_clean"] = df["Name"].str.lower().str.replace(r'[^a-z ]', '', regex=True)
    df["Name_clean"] = df["Name_clean"].str.replace("ladakh", "")
    df["Name_clean"] = df["Name_clean"].str.strip()
    df = df.drop_duplicates(subset=["Name_clean"])

    # REMOVE LOW QUALITY
    df = df[df["score"] > 0.3]

    # 🔥 EMPTY FIX (IMPORTANT)
    if df.empty:
        fallback = destinations.copy()
        fallback = fallback.sort_values("Popularity", ascending=False)
        fallback["score"] = 1.0
        return fallback.head(top_n)

    # NORMALIZE SCORE
    scaler = MinMaxScaler()
    df["score"] = scaler.fit_transform(df[["score"]])

    df = df.sort_values("score", ascending=False)

    return df.head(top_n)

# =========================
# EXPLANATION
# =========================
def explain(row, pt, ps, tm, group, lp):

    reasons = []

    if pt and pt in row["Type"].lower():
        reasons.append(f"matches type ({pt})")

    if ps:
        if ps == row["State"].lower():
            reasons.append(f"in {ps}")
        else:
            reasons.append(f"good alternative near {ps}")

    if tm:
        months = map_season_to_months(tm)
        if any(m in str(row["BestTimeToVisit"]).lower() for m in months):
            reasons.append(f"good for {tm}")

    if group and group in str(row["IdealFor"]).lower():
        reasons.append(f"ideal for {group}")

    if lp and row["score"] > 0.7:
        reasons.append(f"based on your interest in {lp}")

    reasons.append(f"popularity {round(row['Popularity'],1)}")

    return " | ".join(reasons)