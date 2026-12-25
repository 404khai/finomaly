"""
Integration tests for the Telegraph client against a running broker.

Skipped unless ``TELEGRAPH_ADDR`` is set. To run them locally:

    # from a telegraph checkout
    go build -o /tmp/telegraph ./cmd/telegraph
    /tmp/telegraph --listen 127.0.0.1:7171 --data-dir /tmp/telegraph-data &

    TELEGRAPH_ADDR=127.0.0.1:7171 python -m unittest tests.test_telegraph_integration -v
"""
from __future__ import annotations

import json
import os
import threading
import time
import unittest
import uuid

from src.streaming import transport
from src.streaming.telegraph import TelegraphClient, TelegraphError

ADDR = os.environ.get("TELEGRAPH_ADDR")


@unittest.skipUnless(ADDR, "set TELEGRAPH_ADDR to a running Telegraph broker")
class RealBrokerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.topic = f"finomaly-test-{uuid.uuid4().hex[:8]}"
        transport.ensure_topics("telegraph", ADDR, [self.topic])
        self.client = TelegraphClient(ADDR)

    def tearDown(self) -> None:
        try:
            self.client.delete_topic(self.topic)
        finally:
            self.client.close()

    def test_produce_fetch_group_commit_and_resume(self):
        producer = transport.build_producer(
            "telegraph", ADDR, value_serializer=lambda v: json.dumps(v).encode("utf-8")
        )
        for i in range(4):
            producer.send(self.topic, key="C123", value={"i": i})
        producer.close()

        consumer = transport.build_consumer(
            "telegraph",
            [self.topic],
            ADDR,
            group_id=f"fraud-detector-{uuid.uuid4().hex[:8]}",
            value_deserializer=lambda b: json.loads(b.decode("utf-8")),
            consumer_timeout_ms=2000,
        )
        first = next(iter(consumer))
        consumer.close()
        self.assertEqual(first.value, {"i": 0})

        resumed = transport.build_consumer(
            "telegraph",
            [self.topic],
            ADDR,
            group_id=consumer.group_id,
            value_deserializer=lambda b: json.loads(b.decode("utf-8")),
            consumer_timeout_ms=2000,
        )
        rest = [m.value["i"] for m in resumed]
        self.assertEqual(rest, [1, 2, 3])

        committed = resumed._client.fetch_offsets(consumer.group_id)
        resumed.close()
        self.assertEqual([o[2] for o in committed], [4])

    def test_long_poll_waits_for_the_next_record(self):
        producer = transport.build_producer(
            "telegraph", ADDR, value_serializer=lambda v: json.dumps(v).encode("utf-8")
        )
        producer.send(self.topic, key="C1", value={"i": 0})
        producer.close()
        partition = next(
            p["partition"]
            for p in self.client.metadata([self.topic])["topics"][0]["partitions"]
            if p["end_offset"] > 0
        )

        def delayed_produce() -> None:
            time.sleep(0.4)
            p = transport.build_producer(
                "telegraph", ADDR, value_serializer=lambda v: json.dumps(v).encode("utf-8")
            )
            p.send(self.topic, key="C1", value={"i": 1})
            p.close()

        threading.Thread(target=delayed_produce, daemon=True).start()
        start = time.monotonic()
        res = self.client.fetch(self.topic, partition, 1, max_wait_ms=5000)
        elapsed = time.monotonic() - start
        self.assertEqual(len(res["records"]), 1)
        self.assertGreaterEqual(elapsed, 0.25)
        self.assertLess(elapsed, 4.0)

    def test_unknown_topic_produce_raises(self):
        with self.assertRaises(TelegraphError) as ctx:
            self.client.produce(f"missing-{uuid.uuid4().hex[:8]}", 0, [])
        self.assertEqual(ctx.exception.name, "TOPIC_NOT_FOUND")


if __name__ == "__main__":
    unittest.main()
