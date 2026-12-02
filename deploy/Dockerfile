# syntax=docker/dockerfile:1

# RustRAG container image built from the published release artifact.
#
# The image does not compile the crate. It downloads the `amd64.deb` asset from
# the GitHub release, verifies its SHA-256 and installs it. Pass another
# RUSTRAG_VERSION when a newer release is published, and update the checksum.
FROM debian:bookworm-slim

ARG RUSTRAG_VERSION=0.63.0
# Filled from the release `SHA256SUMS` once the v0.63.0 assets are published.
# Empty means the pre-release image is built without checksum verification.
ARG RUSTRAG_DEB_SHA256=
ARG RUSTRAG_DEB_URL=https://github.com/dmitryrusov/RustRAG/releases/download/v${RUSTRAG_VERSION}/rustrag_${RUSTRAG_VERSION}_amd64.deb

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && curl -fsSL -o /tmp/rustrag.deb "${RUSTRAG_DEB_URL}" \
    && if [ -n "${RUSTRAG_DEB_SHA256}" ]; then \
         echo "${RUSTRAG_DEB_SHA256}  /tmp/rustrag.deb" | sha256sum -c -; \
       else \
         echo "warning: RUSTRAG_DEB_SHA256 is empty, release checksum not verified" >&2; \
       fi \
    && apt-get install -y --no-install-recommends /tmp/rustrag.deb \
    && rm -f /tmp/rustrag.deb \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home --home-dir /data --shell /usr/sbin/nologin rustrag \
    && mkdir -p /data/workspaces \
    && chown -R rustrag:rustrag /data

COPY --chmod=0755 deploy/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

ENV RUSTRAG_DATA_DIR=/data/workspaces \
    RUSTRAG_DEFAULT_WORKSPACE=docs

USER rustrag

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8080/health >/dev/null || exit 1

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["serve", "--addr", "0.0.0.0:8080"]
