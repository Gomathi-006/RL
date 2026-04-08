FROM python:3.11-slim

WORKDIR /app
COPY . /app

RUN python -m pip install --upgrade pip && \
    pip install .

EXPOSE 8000
CMD ["uvicorn", "card_battle_env.server.app:app", "--host", "0.0.0.0", "--port", "8000"]

