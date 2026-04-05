import streamlit as st
import pandas as pd
from model import hybrid_recommendation, explain

st.set_page_config(page_title="Travel Recommender", layout="wide")

destinations = pd.read_csv("data/FINAL_DESTINATIONS.csv")

# SAFE IMAGE FUNCTION
def get_image_url(place):
    try:
        words = place.split()[:2]
        query = "%20".join(words)
        return f"https://source.unsplash.com/600x400/?{query},travel"
    except:
        return "https://via.placeholder.com/400x250?text=No+Image"

st.title("🌍 Smart Travel Recommendation System")
st.markdown("✨ AI-powered travel recommendations")

col1, col2, col3 = st.columns(3)

with col1:
    lp = st.selectbox("📍 Place you liked", [""] + sorted(destinations["Name"].unique()))
    pt = st.selectbox("🏝️ Type", ["", "Beach", "Nature", "Adventure", "Heritage"])

with col2:
    ps = st.selectbox("📌 State", [""] + sorted(destinations["State"].unique()))
    tm = st.selectbox("🌦️ Season", ["", "Winter", "Summer", "Monsoon"])

with col3:
    group = st.selectbox("👨‍👩‍👧 Travel Group", ["", "Solo", "Family", "Couple", "Friends"])

if st.button("🚀 Get Recommendations"):

    pt = pt.lower() if pt else ""
    ps = ps.lower() if ps else ""
    tm = tm.lower() if tm else ""
    lp = lp.lower() if lp else ""
    group = group.lower() if group else ""

    results = hybrid_recommendation(pt, ps, tm, group, lp)
    results = results.reset_index(drop=True)

    st.markdown("---")

    if results.empty:
        st.warning("❌ No results found.")
    else:
        st.success("✅ Top recommendations for you")

        for _, row in results.iterrows():

            match_score = int(row["score"] * 100)
            match_score = min(match_score, 100)

            image_url = get_image_url(row["Name"])

            with st.container():
                col1, col2 = st.columns([1, 2])

                with col1:
                    st.image(image_url, width=True)

                with col2:
                    st.markdown(f"## {row['Name']}")
                    st.write(f"📍 {row['State']}")

                    st.progress(match_score / 100)
                    st.write(f"🎯 Match: {match_score}%")

                    st.write("💡", explain(row, pt, ps, tm, group, lp))

            st.markdown("---")