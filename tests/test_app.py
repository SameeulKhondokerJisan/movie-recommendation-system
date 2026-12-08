"""Tests for the recommender, the TMDB proxy, the sentiment model and the Flask routes. No network access."""
import pytest
import requests

import app as app_module


@pytest.fixture
def client():
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def test_recommends_ten_other_movies():
    recs = app_module.rcmd("Avatar")
    assert isinstance(recs, list) and len(recs) == 10
    assert "avatar" not in recs


def test_unknown_title_gets_a_message():
    assert app_module.rcmd("no such movie 12345") == app_module.NOT_FOUND


def test_similarity_route(client):
    response = client.post("/similarity", data={"name": "avatar"})
    assert response.status_code == 200
    assert len(response.get_data(as_text=True).split("---")) == 10


def test_home_page_loads(client):
    assert client.get("/").status_code == 200


def test_sentiment_model_loads_and_labels_reviews():
    assert app_module.clf is not None and app_module.vectorizer is not None
    labels = app_module.clf.predict(app_module.vectorizer.transform(
        ["A wonderful, moving film with great acting.", "Boring, terrible and far too long."]))
    assert list(labels) == [1, 0]


def test_tmdb_proxy_needs_a_key(client, monkeypatch):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    assert client.get("/tmdb/movie/19995").status_code == 503


def test_tmdb_proxy_only_allows_known_paths(client, monkeypatch):
    monkeypatch.setenv("TMDB_API_KEY", "test-key")
    assert client.get("/tmdb/account/1").status_code == 404
    assert client.get("/tmdb/movie/abc").status_code == 404


def test_tmdb_proxy_adds_the_key_server_side(client, monkeypatch):
    monkeypatch.setenv("TMDB_API_KEY", "test-key")
    seen = {}

    class FakeResponse:
        content, status_code, headers = b'{"results": []}', 200, {"Content-Type": "application/json"}

    def fake_get(url, params, timeout):
        seen.update(url=url, params=params)
        return FakeResponse()

    monkeypatch.setattr(app_module.requests, "get", fake_get)
    response = client.get("/tmdb/search/movie?query=avatar&evil=1")
    assert response.status_code == 200
    assert seen["url"].endswith("/search/movie")
    assert seen["params"] == {"query": "avatar", "api_key": "test-key"}


def test_recommend_page_renders_when_imdb_is_unreachable(client, monkeypatch):
    def fail(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(app_module.requests, "get", fail)
    form = {
        "title": "Avatar", "poster": "p.jpg", "overview": "Overview", "rating": "7.2", "vote_count": "100",
        "release_date": "2009-12-10", "runtime": "162", "status": "Released", "genres": "Action",
        "imdb_id": "tt0499549", "rec_movies": '["titanic","aliens"]', "rec_posters": '["a.jpg","b.jpg"]',
        "cast_ids": "[1,2]", "cast_names": '["Actor One","Actor Two"]', "cast_chars": '["Hero","Villain"]',
        "cast_profiles": '["1.jpg","2.jpg"]', "cast_bdays": '["1970-01-01","1980-01-01"]',
        "cast_bios": '["Bio one","Bio two"]', "cast_places": '["Here","There"]',
    }
    response = client.post("/recommend", data=form)
    assert response.status_code == 200
    assert b"Avatar" in response.data
