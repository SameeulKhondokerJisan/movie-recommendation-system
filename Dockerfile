# Python 3.11: the sentiment model needs scikit-learn 1.3.0, which has no wheels for newer Python versions.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

# Pass the TMDB key at run time: docker run -e TMDB_API_KEY=... -p 5000:5000 movie-recommender
EXPOSE 5000
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "app:app"]
