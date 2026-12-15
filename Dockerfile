FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY vera_bot ./vera_bot
COPY bot.py conversation_handlers.py ./

ENV PYTHONUNBUFFERED=1
ENV BOT_DB_PATH=/app/data/vera_state.db
ENV PORT=8080

EXPOSE 8080

# Single worker ensures deterministic shared state + SQLite WAL persistence without worker split-brain
CMD ["sh", "-c", "uvicorn bot:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
