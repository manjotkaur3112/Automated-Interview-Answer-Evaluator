FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/models PORT=5000
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn \
 && python -m spacy download en_core_web_sm
COPY . .
# Models download on first start into /models; mount a volume there to keep them.
# One worker on purpose: the rate limiter keeps its counters in process memory.
EXPOSE 5000
CMD ["sh", "-c", "gunicorn -w 1 --threads 4 -b 0.0.0.0:${PORT} --timeout 180 app:app"]
