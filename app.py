"""Flask app: content-based movie recommendations, movie details from TMDB through a server-side proxy,
and a sentiment label for each IMDB user review."""
import logging
import os
import pickle
import re
from functools import lru_cache
from pathlib import Path

import bs4 as bs
import numpy as np
import pandas as pd
import requests
from flask import Flask, abort, jsonify, render_template, request
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
MOVIES_CSV = BASE_DIR / "Artifacts" / "main_data.csv"
# Sentiment model and TF-IDF vectorizer saved by NoteBook_Experiments/Sentimental Analysis on Reviews.ipynb
# (scikit-learn 1.3.0, the version pinned in requirements.txt).
SENTIMENT_MODEL = BASE_DIR / "NoteBook_Experiments" / "best_model.pkl"
SENTIMENT_VECTORIZER = BASE_DIR / "NoteBook_Experiments" / "tranform.pkl"

TMDB_API = "https://api.themoviedb.org/3"
TMDB_ALLOWED = [r"search/movie", r"movie/\d+", r"movie/\d+/credits", r"person/\d+"]
TMDB_PARAMS = {"query", "page", "language"}
NOT_FOUND = ("Sorry! The movie you requested is not in our database. "
             "Please check the spelling or try with some other movies")

log = logging.getLogger(__name__)
app = Flask(__name__)


def load_pickle(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except (OSError, pickle.UnpicklingError, AttributeError, ImportError) as e:
        log.warning("Could not load %s: %s", path, e)
        return None


clf = load_pickle(SENTIMENT_MODEL)
vectorizer = load_pickle(SENTIMENT_VECTORIZER)


@lru_cache(maxsize=1)
def movie_index():
    """Movie table and the bag-of-words matrix of director, top three actors and genres (built once)."""
    data = pd.read_csv(MOVIES_CSV)
    count_matrix = CountVectorizer().fit_transform(data["comb"])
    return data, count_matrix


def rcmd(title):
    """Ten most similar movies by cosine similarity, or a message when the title is unknown."""
    data, count_matrix = movie_index()
    matches = data.index[data["movie_title"] == title.lower()]
    if len(matches) == 0:
        return NOT_FOUND
    i = matches[0]
    scores = cosine_similarity(count_matrix[i], count_matrix).ravel()
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[1:11]  # first item is the movie itself
    return [data["movie_title"][j] for j, _ in ranked]


def convert_to_list(my_list):
    """Turn the string '["abc","def"]' sent by the page into ['abc', 'def']."""
    my_list = my_list.split('","')
    my_list[0] = my_list[0].replace('["', '')
    my_list[-1] = my_list[-1].replace('"]', '')
    return my_list


def get_suggestions():
    return list(movie_index()[0]["movie_title"].str.capitalize())


def imdb_reviews(imdb_id):
    """User reviews from the IMDB reviews page with a Good/Bad label; empty when the page cannot be read."""
    if not re.fullmatch(r"tt\d+", imdb_id or ""):
        return {}
    try:
        page = requests.get(f"https://www.imdb.com/title/{imdb_id}/reviews", timeout=10,
                            headers={"User-Agent": "Mozilla/5.0"})
        page.raise_for_status()
    except requests.RequestException as e:
        log.warning("IMDB reviews unavailable for %s: %s", imdb_id, e)
        return {}
    soup = bs.BeautifulSoup(page.text, "lxml")
    reviews = {}
    for div in soup.find_all("div", {"class": "text show-more__control"}):
        if div.string:
            label = "-"
            if clf is not None and vectorizer is not None:
                label = "Good" if clf.predict(vectorizer.transform(np.array([div.string])))[0] else "Bad"
            reviews[div.string] = label
    return reviews


@app.route("/")
@app.route("/home")
def home():
    return render_template("home.html", suggestions=get_suggestions())


@app.route("/similarity", methods=["POST"])
def similarity():
    rc = rcmd(request.form.get("name", ""))
    return rc if isinstance(rc, str) else "---".join(rc)


@app.get("/tmdb/<path:endpoint>")
def tmdb(endpoint):
    """Server-side proxy for the TMDB calls made by static/recommend.js, so the API key never reaches the browser."""
    if not any(re.fullmatch(p, endpoint) for p in TMDB_ALLOWED):
        abort(404)
    key = os.environ.get("TMDB_API_KEY")
    if not key:
        return jsonify(error="TMDB_API_KEY is not set on the server"), 503
    params = {k: v for k, v in request.args.items() if k in TMDB_PARAMS}
    params["api_key"] = key
    try:
        r = requests.get(f"{TMDB_API}/{endpoint}", params=params, timeout=10)
    except requests.RequestException:
        return jsonify(error="TMDB request failed"), 502
    return r.content, r.status_code, {"Content-Type": r.headers.get("Content-Type", "application/json")}


@app.route("/recommend", methods=["POST"])
def recommend():
    f = request.form
    rec_movies = convert_to_list(f["rec_movies"])
    rec_posters = convert_to_list(f["rec_posters"])
    cast_names = convert_to_list(f["cast_names"])
    cast_chars = convert_to_list(f["cast_chars"])
    cast_profiles = convert_to_list(f["cast_profiles"])
    cast_bdays = convert_to_list(f["cast_bdays"])
    cast_bios = convert_to_list(f["cast_bios"])
    cast_places = convert_to_list(f["cast_places"])
    cast_ids = f["cast_ids"].strip("[]").split(",")
    cast_bios = [bio.replace(r'\n', '\n').replace(r'\"', '"') for bio in cast_bios]

    movie_cards = dict(zip(rec_posters, rec_movies))
    casts = {cast_names[i]: [cast_ids[i], cast_chars[i], cast_profiles[i]] for i in range(len(cast_profiles))}
    cast_details = {cast_names[i]: [cast_ids[i], cast_profiles[i], cast_bdays[i], cast_places[i], cast_bios[i]]
                    for i in range(len(cast_places))}

    return render_template("recommend.html", title=f["title"], poster=f["poster"], overview=f["overview"],
                           vote_average=f["rating"], vote_count=f["vote_count"], release_date=f["release_date"],
                           runtime=f["runtime"], status=f["status"], genres=f["genres"], movie_cards=movie_cards,
                           reviews=imdb_reviews(f["imdb_id"]), casts=casts, cast_details=cast_details)


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", host="0.0.0.0", port=5000)
