FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/home/user \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false STREAMLIT_SERVER_HEADLESS=true
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check
COPY app.py space_client.py check_ui.py ./
USER 1000
RUN python check_ui.py
EXPOSE 7860
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=7860", "--server.fileWatcherType=none", "--theme.base=light", "--theme.primaryColor=#12736f", "--theme.textColor=#102c40", "--theme.secondaryBackgroundColor=#f0f5f7"]
