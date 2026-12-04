# ADA — HF Space. Boots the console (UI + API) and the LAMINUS bridge,
# pulling weights + mind snapshot from the model repo XSamaelX/Ada.
# Keep the Space paused unless actively running.
FROM python:3.12-slim

WORKDIR /app
ENV HF_HOME=/tmp/hf PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ada/ ada/
COPY dashboard/ dashboard/
COPY ada.json boot.py ./

EXPOSE 7860
CMD ["python", "boot.py"]
