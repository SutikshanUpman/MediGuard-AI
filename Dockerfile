FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY mediguard ./mediguard
COPY agents ./agents
COPY server ./server
COPY openenv.yaml README.md entrypoint.sh ./
RUN chmod +x entrypoint.sh

EXPOSE 7860

CMD ["./entrypoint.sh"]
