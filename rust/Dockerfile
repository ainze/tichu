# syntax=docker/dockerfile:1
# The bot service in Rust. Same web API as docker/Dockerfile (Python).
#
#   docker build -f rust/Dockerfile --build-context models=<export-root> \
#       --build-arg MODEL=<export dir name> -t tichu-service-rust rust

FROM rust:1-slim AS build
WORKDIR /build
# Static, so the final image needs nothing but the binary.
ENV RUSTFLAGS="-C target-feature=+crt-static"
# The whole workspace: cargo needs every member's manifest. Only the service is built.
COPY Cargo.toml Cargo.lock ./
COPY core ./core
COPY service ./service
COPY python ./python
ENV CARGO_PROFILE_RELEASE_STRIP=true
RUN cargo build --release --target x86_64-unknown-linux-gnu -p tichu-service --bin tichu-service

# The exported nets are TorchScript; this stage writes their weights as safetensors.
FROM python:3.13-slim AS weights
RUN pip install --no-cache-dir torch==2.11.0 numpy \
    --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
COPY export_weights.py /
ARG MODEL
COPY --from=models ${MODEL}/ /model/
RUN python /export_weights.py /model /weights.safetensors

FROM scratch
COPY --from=build /build/target/x86_64-unknown-linux-gnu/release/tichu-service /tichu-service
COPY --from=weights /weights.safetensors /app/weights.safetensors
ARG MODEL
# Grandmaster deals its imagined hands with the ranges net trained for this model
# (ADR-0051). The build fails if the export dir has none.
COPY --from=models ${MODEL}/ranges.safetensors /app/ranges.safetensors
ENV TICHU_MODEL_ID=${MODEL}
ENV TICHU_RANGES=/app/ranges.safetensors
# Grandmaster's wider search (ADR-0054). 0 = the search of ADR-0049, about 3 times faster.
ENV TICHU_SEARCH_WIDE=1
# Strict input: answer 400 to a state with a field missing, instead of playing on
# zeros. Set either to 0 to turn it off.
ENV TICHU_REQUIRE_V7=1
ENV TICHU_REQUIRE_V8=1
# Log lines carry this zone's time.
ENV TZ=Europe/Brussels
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 CMD ["/tichu-service", "health"]
CMD ["/tichu-service"]
