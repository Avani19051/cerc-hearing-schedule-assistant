FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
COPY requirements-full.txt .
RUN pip install --no-cache-dir -r requirements-full.txt
COPY hearing_scheduler/ hearing_scheduler/
COPY tests/ tests/
COPY app.py pytest.ini ./
# fail the build if the tests fail
RUN python -m pytest -q tests
EXPOSE 8501
# CCMAS_URL, OPENAI_API_KEY and DATABASE_URL are passed at run time, never baked into the image
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
