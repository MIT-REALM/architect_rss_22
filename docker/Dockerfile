# Robust Counterexample-guided Optimization for Planning from Differentiable
# Temporal Logic (Dawson and Fan, IROS 2022): satellite rendezvous missions.
#
# Build, from the root of the repository:
#         docker build -f docker/Dockerfile -t architect:demo .
# Demo:   docker run --rm --cpus=2 architect:demo
# Study:  docker run --rm --cpus=2 -v "$PWD/results:/out" -e OUT_DIR=/out \
#           architect:demo python docker/run_satellite.py --mission 1 \
#           --methods cg,nl64,nl32,nl1 --seeds 0-49 --workers 2
#         docker run --rm -v "$PWD/results:/out" -e OUT_DIR=/out \
#           architect:demo python docker/evaluate.py
#         (the mounted folder must be writable by user id 1000)
#
# Only for architect/examples/satellite_stl, on the CPU. Not installed: pymc3 and
# arviz, which only other examples need, and torch, which no file imports. The
# mixed-integer baseline needs a Gurobi licence and is not included.
FROM python:3.9-slim-bullseye

WORKDIR /architect
COPY docker/requirements.txt /architect/docker/requirements.txt
RUN pip install --no-cache-dir -r docker/requirements.txt

COPY setup.py setup.cfg README.md /architect/
COPY architect /architect/architect
COPY logs/satellite_stl /architect/logs/satellite_stl
COPY docker /architect/docker
RUN pip install --no-cache-dir --no-deps -e . \
    && useradd --create-home --uid 1000 demo

ENV MPLBACKEND=Agg \
    JAX_PLATFORM_NAME=cpu \
    PYTHONUNBUFFERED=1
USER demo
CMD ["python", "docker/demo.py"]
