FROM python:3.12-slim-bookworm

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY templates templates
COPY scripts scripts

ARG GIT_COMMIT=dev
ENV PORT=8000 GIT_COMMIT=${GIT_COMMIT}
RUN useradd -m appuser
USER appuser
EXPOSE 8000
# Timeout amplio: una respuesta puede encadenar varias llamadas al modelo.
CMD ["sh", "-c", "gunicorn app.wsgi:app --bind 0.0.0.0:${PORT} --workers 2 --threads 4 --timeout 180"]
