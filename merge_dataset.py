import pandas as pd
import json

# Load old dataset
old_df = pd.read_csv("data/Expanded_Destinations.csv")

# Load JSON
import pandas as pd
import json

# Load old dataset
old_df = pd.read_csv("data/Expanded_Destinations.csv")

# 🔥 FIX HERE
with open("data/india_tourism_dataset.json", encoding="utf-8") as f:
    india_data = json.load(f)

india_df = pd.DataFrame(india_data)


# Convert JSON
india_df_clean = pd.DataFrame({
    "DestinationID": india_df["id"],
    "Name": india_df["destination_name"],
    "State": india_df["state"],
    "Type": india_df["trip_types"].apply(lambda x: ", ".join(x)),
    "Popularity": india_df["popularity_score"],
    "BestTimeToVisit": india_df["best_seasons"].apply(lambda x: ", ".join(x)),
    "Activities": india_df["activities_available"].apply(lambda x: ", ".join(x)),
    "IdealFor": india_df["ideal_for"].apply(lambda x: ", ".join(x))
})

# Add missing columns to old dataset
old_df["Activities"] = ""
old_df["IdealFor"] = ""

# Merge
final_df = pd.concat([old_df, india_df_clean], ignore_index=True)

# Remove duplicates
final_df = final_df.drop_duplicates(subset=["Name"]).reset_index(drop=True)

# Save
final_df.to_csv("data/FINAL_DESTINATIONS.csv", index=False)

print("✅ Dataset merged successfully!")