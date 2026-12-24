FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY mediguard ./mediguard
COPY agents ./agents
COPY train ./train
COPY server ./server
COPY eval.py openenv.yaml README.md entrypoint.sh ./
RUN chmod +x entrypoint.sh

EXPOSE 7860

CMD ["./entrypoint.sh"]
