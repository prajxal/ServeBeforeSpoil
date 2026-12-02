FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data/raw ./data/raw
COPY pytest.ini .

RUN python -m app.engine.cleaning && python -m app.engine.evaluation --out data/clean/evaluation.json

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
