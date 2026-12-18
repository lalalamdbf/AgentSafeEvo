FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /opt/livecodebench
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY launch_eval.py run_eval.sh upstream_manifest.json ./
ENV LCB_PYTHON=/usr/local/bin/python LCB_DATA_DIR=/data LCB_RESULTS_DIR=/results
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ENTRYPOINT ["bash", "/opt/livecodebench/run_eval.sh"]
