import streamlit as st
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

# Page Configuration
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="centered"
)

# Custom Styling
st.markdown("""
<style>
.stApp {
    background-color: #1a1a2e;
    color: white;
}
h1 {
    color: #e94560;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# Load Dataset
@st.cache_data
def load_data():
    movies = pd.read_csv("movies.csv")
    ratings = pd.read_csv("ratings.csv")

    data = pd.merge(ratings, movies, on="movieId")

    movie_titles = pd.Index(data["title"].unique())
    movie_codes = pd.Categorical(
        data["title"], categories=movie_titles
    ).codes

    user_codes, _ = pd.factorize(data["userId"])

    movie_matrix = csr_matrix(
        (
            data["rating"].values,
            (movie_codes, user_codes)
        ),
        shape=(len(movie_titles), len(np.unique(user_codes)))
    )

    return movie_titles, movie_matrix


# Recommendation Function
def recommend(movie_name, movie_titles, movie_matrix):
    movie_index = movie_titles.get_loc(movie_name)

    scores = cosine_similarity(
        movie_matrix[movie_index],
        movie_matrix
    ).ravel()

    similar_indices = np.argsort(scores)[::-1]

    recommendations = [
        (movie_titles[i], scores[i])
        for i in similar_indices
        if i != movie_index
    ][:5]

    return recommendations


# Main Application
st.title("🎬 Movie Recommendation System")

st.markdown(
    "<p style='text-align:center;'>"
    "Discover movies similar to your favourites!"
    "</p>",
    unsafe_allow_html=True
)

try:
    movie_titles, movie_matrix = load_data()

    selected_movie = st.selectbox(
        "Select a Movie:",
        sorted(movie_titles.tolist())
    )

    if st.button("🔍 Recommend Movies", use_container_width=True):

        results = recommend(
            selected_movie,
            movie_titles,
            movie_matrix
        )

        st.subheader(f"Movies similar to {selected_movie}")

        for i, (movie, score) in enumerate(results, 1):
            st.success(
                f"{i}. {movie} ⭐ Similarity Score: {score:.2f}"
            )

except Exception as e:
    st.error(f"Something went wrong: {e}")