import pandas as pd
import pickle

# --- Restaurants ---
df = pd.read_csv("barcelona-guide/data/restaurants.csv")
bcn = df[df["City"] == "Barcelona"].copy()

# Keep the columns we need
bcn = bcn[["Name", "Cuisine Style", "Ranking", "Rating", "Price Range", "Number of Reviews"]]
bcn = bcn.dropna(subset=["Name", "Rating"])

# Build a text description for each restaurant
bcn["text"] = bcn.apply(lambda r:
    f"Restaurant: {r['Name']}. "
    f"Cuisine: {r['Cuisine Style']}. "
    f"Rating: {r['Rating']}/5. "
    f"Price: {r['Price Range']}. "
    f"Reviews: {r['Number of Reviews']}.",
    axis=1
)

bcn.to_csv("barcelona-guide/data/barcelona_restaurants_clean.csv", index=False)
print(f"Saved {len(bcn)} restaurants")

# --- Reviews (Zenodo .pkl) ---
with open("barcelona-guide/data/reviews.pkl", "rb") as f:
    reviews_data = pickle.load(f)

print(type(reviews_data))
if isinstance(reviews_data, dict):
    print("Keys:", reviews_data.keys())
elif hasattr(reviews_data, 'columns'):
    print("DataFrame columns:", reviews_data.columns.tolist())
    print(reviews_data.head(2))

# Structure: a dict with users/items/reviews tables
# No city column — take all English/Spanish reviews
reviews_df = reviews_data
bcn_reviews = reviews_df[reviews_df["language"].isin(["en", "es"])].head(2000)
bcn_reviews = bcn_reviews[["reviewId", "title", "text", "rating", "language", "url"]]
bcn_reviews.to_csv("barcelona-guide/data/barcelona_reviews_clean.csv", index=False)
print(f"Saved {len(bcn_reviews)} reviews")