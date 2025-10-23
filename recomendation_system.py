# 📦 Import libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import euclidean_distances

# 📂 Load your dataset
df = pd.read_csv("swiggy_clean_csv.csv")

# 🧹 Select relevant columns
features = ['city', 'rating', 'rating_count', 'cost', 'cuisine', 'state']
target = 'name'

# Drop rows with missing key values
df = df.dropna(subset=features + [target]).reset_index(drop=True)

# ⚙️ Define preprocessing for numeric and categorical features
numeric_features = ['rating', 'rating_count', 'cost']
categorical_features = ['city', 'cuisine', 'state']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

# 🧠 Find best K using Silhouette Score
X = df[features]
X_processed = preprocessor.fit_transform(X)

best_k = 4
best_score = -1
# for k in range(2, 11):  # test K values from 2 to 10
#     kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
#     cluster_labels = kmeans.fit_predict(X_processed)
#     score = silhouette_score(X_processed, cluster_labels)
#     print(f"K={k}, Silhouette Score={score:.4f}")
#     if score > best_score:
#         best_k = k
#         best_score = score

print(f"\n✅ Best K: {best_k} (Silhouette Score: {best_score:.4f})")


# 🧩 Train final model
final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df['Cluster'] = final_kmeans.fit_predict(X_processed)

# 💡 Recommendation function
# def recommend(name, df, n_recommendations=5):
#     if name not in df['name'].values:
#         print("❌ Name not found in dataset.")
#         return
    
#     cluster = df.loc[df['name'] == name, 'Cluster'].values[0]
#     similar_items = df[df['Cluster'] == cluster]['name'].unique()
    
#     print(f"\n🍽️ Recommendations similar to '{name}':")
#     for i, item in enumerate(similar_items[:n_recommendations]):
#         print(f"{i+1}. {item}")
# 

def recommend(cuisine, rating, rating_count, cost, df, n_recommendations=5):
    """
    Recommend similar restaurants/items based on cuisine, rating, rating_count, and cost.
    Works even if preprocessor expects city/state columns.
    """
    # ✅ Keep same column structure as training
    input_data = pd.DataFrame([[ 'N/A', rating, rating_count, cost, cuisine, 'N/A' ]],
                              columns=['city', 'rating', 'rating_count', 'cost', 'cuisine', 'state'])
    
    # ✅ Transform input using the same preprocessor
    input_processed = preprocessor.transform(input_data)

    # ✅ Predict cluster
    cluster_label = final_kmeans.predict(input_processed)[0]

    # ✅ Get all members from same cluster
    cluster_members = df[df['Cluster'] == cluster_label].copy()

    # ✅ Extract cluster features for distance comparison
    cluster_features = preprocessor.transform(
        cluster_members[['city', 'rating', 'rating_count', 'cost', 'cuisine', 'state']]
    )

    # ✅ Compute Euclidean distances
    distances = euclidean_distances(input_processed, cluster_features)[0]
    cluster_members['similarity_score'] = distances

    # ✅ Sort & pick top results
    recommendations = (
        cluster_members
        .sort_values('similarity_score', ascending=True)
        [['name', 'city', 'state', 'cuisine', 'rating', 'cost', 'similarity_score']]
        .drop_duplicates('name')
        .head(n_recommendations)
    )

    print(f"\n🍽️ Top {n_recommendations} Recommendations for cuisine='{cuisine}', rating={rating}, cost={cost}:\n")
    print(recommendations.to_string(index=False))

# 🧾 Example usage
recommend(cuisine='Italian-American,Fast Food', rating=4.2, rating_count=1200, cost=400, df=df)

# recommend(cuisine='Beverages,Pizzas', city='Abohar', state='N/A', df=df)

# 🧾 Example usage
# recommend("Domino's Pizza", df)
