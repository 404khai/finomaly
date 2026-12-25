"""
Streaming-backend selection for finomaly.

The transaction stream runs on one of two interchangeable backends:

  ``kafka``      Redpanda through kafka-python (the original path).
  ``telegraph``  Telegraph through :mod:`src.streaming.telegraph`, a
                 standard-library client for Telegraph's own binary protocol.

Both backends expose the small surface the pipeline uses: a producer with
``send(topic, key=..., value=...)``, ``flush()`` and ``close()``, and an
iterable consumer yielding messages with ``.value`` and ``.key``.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable

BACKENDS = ("kafka", "telegraph")
DEFAULT_BOOTSTRAPS = {
    "kafka": "localhost:19092",
    "telegraph": "localhost:7171",
}


def check_backend(backend: str) -> str:
    if backend not in BACKENDS:
        raise ValueError(
            f"unknown streaming backend {backend!r}; expected one of {', '.join(BACKENDS)}"
        )
    return backend


def default_bootstrap(backend: str) -> str:
    return DEFAULT_BOOTSTRAPS[check_backend(backend)]


def build_producer(
    backend: str,
    bootstrap: str | None = None,
    *,
    value_serializer: Callable[[Any], bytes] | None = None,
    key_serializer: Callable[[Any], bytes] | None = None,
    acks: str | int = "all",
    **kafka_options: Any,
):
    """Return a producer for ``backend``; ``kafka_options`` apply to Kafka only."""
    backend = check_backend(backend)
    bootstrap = bootstrap or default_bootstrap(backend)
    if backend == "kafka":
        from kafka import KafkaProducer

        return KafkaProducer(
            bootstrap_servers=bootstrap,
            value_serializer=value_serializer,
            key_serializer=key_serializer,
            acks=acks,
            **kafka_options,
        )
    from src.streaming.telegraph import TelegraphProducer

    telegraph_acks = -1 if acks in ("all", -1) else int(acks)
    return TelegraphProducer(
        bootstrap,
        value_serializer=value_serializer,
        key_serializer=key_serializer,
        acks=telegraph_acks,
    )


def build_consumer(
    backend: str,
    topics: list[str] | str,
    bootstrap: str | None = None,
    group_id: str = "fraud-detector",
    *,
    value_deserializer: Callable[[bytes], Any] | None = None,
    key_deserializer: Callable[[bytes], Any] | None = None,
    auto_offset_reset: str = "earliest",
    enable_auto_commit: bool = True,
    consumer_timeout_ms: int = 60_000,
    **kafka_options: Any,
):
    """Return a consumer for ``backend``; ``kafka_options`` apply to Kafka only."""
    backend = check_backend(backend)
    bootstrap = bootstrap or default_bootstrap(backend)
    if backend == "kafka":
        from kafka import KafkaConsumer

        return KafkaConsumer(
            topics,
            bootstrap_servers=bootstrap,
            group_id=group_id,
            auto_offset_reset=auto_offset_reset,
            enable_auto_commit=enable_auto_commit,
            value_deserializer=value_deserializer,
            key_deserializer=key_deserializer,
            consumer_timeout_ms=consumer_timeout_ms,
            **kafka_options,
        )
    from src.streaming.telegraph import TelegraphConsumer

    return TelegraphConsumer(
        topics,
        bootstrap,
        group_id=group_id,
        value_deserializer=value_deserializer,
        key_deserializer=key_deserializer,
        auto_offset_reset=auto_offset_reset,
        enable_auto_commit=enable_auto_commit,
        consumer_timeout_ms=consumer_timeout_ms,
    )


def ensure_topics(backend: str, bootstrap: str | None, topics: Iterable[str]) -> None:
    """Create the topics when the backend does not auto-create them.

    Redpanda is started with auto-creation on, so this is a no-op for Kafka.
    Telegraph requires an explicit CREATE_TOPIC; an existing topic is kept.
    """
    backend = check_backend(backend)
    if backend != "telegraph":
        return
    from src.streaming.telegraph import TelegraphClient

    client = TelegraphClient(bootstrap or default_bootstrap(backend))
    try:
        for topic in topics:
            client.create_topic(topic)
    finally:
        client.close()
