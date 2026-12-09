FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends make pandoc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# One BLAS thread: faster for many small decompositions, and the same results everywhere.
ENV PYTHONPATH=/work/src \
    MPLBACKEND=Agg \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /work
