# app.py

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import euclidean_distances

# ------------------------------
# 📂 Load and preprocess dataset
# ------------------------------
@st.cache_data
def load_and_train_model():
    df = pd.read_csv("swiggy_clean_csv.csv")

    # Select features
    features = ['city', 'rating', 'rating_count', 'cost', 'cuisine', 'state']
    target = 'name'

    # Drop missing
    df = df.dropna(subset=features + [target]).reset_index(drop=True)

    # Define preprocessing
    numeric_features = ['rating', 'rating_count', 'cost']
    categorical_features = ['city', 'cuisine', 'state']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ]
    )

    X = df[features]
    X_processed = preprocessor.fit_transform(X)

    # Choose best K (you can adjust or fix)
    best_k = 4
    # You can optionally compute silhouette score to tune K automatically
    # best_score = -1
    # for k in range(2, 11):
    #     kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    #     cluster_labels = kmeans.fit_predict(X_processed)
    #     score = silhouette_score(X_processed, cluster_labels)
    #     if score > best_score:
    #         best_k = k
    #         best_score = score

    # Train model
    final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df['Cluster'] = final_kmeans.fit_predict(X_processed)

    return df, preprocessor, final_kmeans


# ------------------------------
# 🔍 Recommendation Function
# ------------------------------
def recommend(cuisine, rating, rating_count, cost, df, preprocessor, model, n_recommendations=5):
    # Prepare input
    input_data = pd.DataFrame([[ 'N/A', rating, rating_count, cost, cuisine, 'N/A' ]],
                              columns=['city', 'rating', 'rating_count', 'cost', 'cuisine', 'state'])

    input_processed = preprocessor.transform(input_data)
    cluster_label = model.predict(input_processed)[0]

    # Get cluster members
    cluster_members = df[df['Cluster'] == cluster_label].copy()

    # Compute distances within cluster
    cluster_features = preprocessor.transform(
        cluster_members[['city', 'rating', 'rating_count', 'cost', 'cuisine', 'state']]
    )
    distances = euclidean_distances(input_processed, cluster_features)[0]
    cluster_members['similarity_score'] = distances

    # Sort & pick top
    recommendations = (
        cluster_members
        .sort_values('similarity_score', ascending=True)
        [['name', 'city', 'state', 'cuisine', 'rating', 'cost', 'similarity_score']]
        .drop_duplicates('name')
        .head(n_recommendations)
    )

    return recommendations


# ------------------------------
# 🎨 Streamlit UI
# ------------------------------
st.set_page_config(page_title="Swiggy Restaurant Recommender", page_icon="🍽️", layout="wide")

st.title("🍽️ Swiggy Restaurant Recommendation System")
st.markdown("Get restaurant recommendations based on cuisine, rating, rating count, and cost!")

# Load model and data
with st.spinner("Loading and training model..."):
    df, preprocessor, model = load_and_train_model()
st.success("Model ready!")

# Sidebar Input
st.sidebar.header("🔧 Input Parameters")

cuisine_input = st.sidebar.text_input("Cuisine", value="Italian-American,Fast Food")
rating_input = st.sidebar.slider("Rating", 0.0, 5.0, 4.2, 0.1)
rating_count_input = st.sidebar.number_input("Rating Count", min_value=0, value=1200, step=50)
cost_input = st.sidebar.number_input("Cost for Two", min_value=0, value=400, step=50)
n_recommend = st.sidebar.slider("Number of Recommendations", 1, 10, 5)

if st.sidebar.button("Get Recommendations"):
    with st.spinner("Finding recommendations..."):
        recommendations = recommend(
            cuisine=cuisine_input,
            rating=rating_input,
            rating_count=rating_count_input,
            cost=cost_input,
            df=df,
            preprocessor=preprocessor,
            model=model,
            n_recommendations=n_recommend
        )

    st.subheader(f"🍴 Top {n_recommend} Recommendations for '{cuisine_input}'")
    st.dataframe(recommendations, use_container_width=True)

else:
    st.info("Enter your preferences in the sidebar and click **Get Recommendations**.")

