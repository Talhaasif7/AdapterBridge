FROM python:3.13-slim

LABEL org.opencontainers.image.title="AdapterBridge" \
      org.opencontainers.image.source="https://github.com/Talhaasif7/adapterbridge" \
      org.opencontainers.image.licenses="Apache-2.0"

COPY pyproject.toml README.md /src/
COPY src/ /src/src/
COPY scripts/k8s-init-container.sh /usr/local/bin/adapterbridge-init
RUN pip install --no-cache-dir /src && rm -r /src && chmod +x /usr/local/bin/adapterbridge-init \
    && useradd -m -u 10001 adapterbridge

USER adapterbridge
WORKDIR /workspace
ENTRYPOINT ["adapterbridge"]
CMD ["--help"]
