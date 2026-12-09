# Movie Recommendation System

[![CI](https://github.com/SameeulKhondokerJisan/movie-recommendation-system/actions/workflows/ci.yml/badge.svg)](https://github.com/SameeulKhondokerJisan/movie-recommendation-system/actions/workflows/ci.yml)

A Flask web app that recommends ten similar movies for a title, shows the movie's details, cast and posters from the TMDB API, and labels IMDB user reviews as good or bad with a sentiment model.

## How it works

- Recommendations (content-based): `Artifacts/main_data.csv` holds 6,010 movies. For each, the director, the top three actors and the genres form one text field; `CountVectorizer` turns it into word counts and cosine similarity ranks the other movies. The app returns the ten closest.
- Movie details: The page asks TMDB for the movie, its cast and the posters of the recommendations. The calls go through the app's `/tmdb/...` proxy, which adds the API key on the server, so the key never reaches the browser.
- Review sentiment: The app reads the movie's user reviews from IMDB and labels each with a support vector classifier on TF-IDF features, trained in `NoteBook_Experiments/Sentimental Analysis on Reviews.ipynb` on the labelled sentences in `Artifacts/reviews.txt`.

Notebooks in `NoteBook_Experiments/` cover the data preparation, the recommender and the sentiment model.

## Run it

You need a TMDB API key (free account at themoviedb.org, then Settings > API). Use Python 3.11: the sentiment model was saved with scikit-learn 1.3.0, which has no wheels for newer Python versions.

```bash
git clone https://github.com/SameeulKhondokerJisan/movie-recommendation-system.git
cd movie-recommendation-system
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export TMDB_API_KEY=your_tmdb_key
python app.py
```

Open `http://localhost:5000`. Set `FLASK_DEBUG=1` only on your own machine; debug mode is off by default.

## Docker

```bash
docker build -t movie-recommender .
docker run -e TMDB_API_KEY=your_tmdb_key -p 5000:5000 movie-recommender
```

The image runs the app with gunicorn as a non-root user.

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest -q
```

The tests cover the recommender, the sentiment model, the TMDB proxy (key handling and allowed paths, with TMDB mocked) and the result page when IMDB is unreachable. They need no network. GitHub Actions runs them and a Docker build with a request to the home page on every push and pull request.

## Limitations

- IMDB can change the layout of its review pages; when the scraper finds no reviews, the page shows none.
- Recommendations only cover the 6,010 titles in `main_data.csv`, matched by exact title.

## Future improvements

- Collaborative filtering and a hybrid recommender
- User accounts and a watchlist

## Credits

This project started from code by Kalyan.

## License

GPL-3.0. See [LICENSE](LICENSE).
