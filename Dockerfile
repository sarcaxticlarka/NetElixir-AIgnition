FROM node:22-slim AS frontend-build
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS backend
WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY dataset/ ./dataset/
COPY pickle/ ./pickle/
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

ENV DATA_DIR=/app/dataset
ENV MODEL_PATH=/app/pickle/model.pkl
EXPOSE 8000

CMD ["python3", "src/server.py"]
