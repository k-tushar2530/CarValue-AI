FROM python:3.12.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-model.txt requirements-dashboard.txt ./

RUN python -m venv /opt/model && /opt/model/bin/pip install --no-cache-dir -r requirements-model.txt

RUN python -m venv /opt/dashboard && /opt/dashboard/bin/pip install --no-cache-dir -r requirements-dashboard.txt

COPY . .

ENV CARVALUE_MODEL_PYTHON=/opt/model/bin/python
ENV PYTHONUNBUFFERED=1
ENV PORT=10000

RUN echo '{"row_index":0,"km_driven":25000,"owner":"First Owner","seller_type":"Individual"}' | /opt/model/bin/python carvalue_app.py --predict-json

EXPOSE 10000

CMD ["sh", "-c", "exec /opt/dashboard/bin/python -m streamlit run carvalue_app.py --server.address=0.0.0.0 --server.port=$PORT --server.headless=true --theme.base=light"]
