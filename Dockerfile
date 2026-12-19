FROM python:3.11-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir .
EXPOSE 8765
CMD ["rsitree", "serve", "--db", "data/rsitree.sqlite3", "--cache", "data/llm_cache.sqlite3", "--seed-if-empty", "--host", "0.0.0.0", "--port", "8765"]
