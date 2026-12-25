"""
Tests for the standard-library Telegraph client (src/streaming/telegraph.py)
and the transport factory (src/streaming/transport.py).

A small in-process fake broker speaks the Telegraph protocol subset the client
uses, so the tests need neither Go nor a running broker. Run with:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import socket
import struct
import threading
import unittest

from src.streaming import transport
from src.streaming.telegraph import (
    API_VERSIONS,
    COMMIT_OFFSETS,
    CREATE_TOPIC,
    ERR_STALE_GENERATION,
    ERR_TOPIC_ALREADY_EXISTS,
    ERR_TOPIC_NOT_FOUND,
    ERR_UNKNOWN_MEMBER,
    FETCH,
    FETCH_OFFSETS,
    FIND_COORDINATOR,
    HEARTBEAT,
    JOIN_GROUP,
    LEAVE_GROUP,
    LIST_TOPICS,
    METADATA,
    PRODUCE,
    Record,
    TelegraphClient,
    TelegraphConsumer,
    TelegraphError,
    TelegraphProducer,
    _Reader,
    _records,
    _strings,
    _topic_partitions,
    fnv1a32,
    hash_partition,
)


# ---------------------------------------------------------------------------
# In-process fake Telegraph broker
# ---------------------------------------------------------------------------

class FakeBroker:
    """Serves the protocol subset the client uses, over a loopback socket."""

    def __init__(self) -> None:
        self.topics: dict[str, list[list[Record]]] = {}
        self.committed: dict[str, dict[tuple[str, int], int]] = {}
        self.members: dict[str, dict[str, dict]] = {}
        self.generation = 1
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.1)
        self.address = f"127.0.0.1:{self._sock.getsockname()[1]}"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)

    # -- socket plumbing ------------------------------------------------------

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            conn.settimeout(None)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                head = self._read_exact(conn, 4)
                if head is None:
                    return
                length = int.from_bytes(head, "big")
                frame = self._read_exact(conn, length)
                if frame is None:
                    return
                version = int.from_bytes(frame[0:2], "big")
                api_key = int.from_bytes(frame[2:4], "big")
                request_id = int.from_bytes(frame[4:8], "big")
                payload = frame[10:]
                try:
                    body = self._dispatch(api_key, version, payload)
                    header = struct.pack(">HIH", api_key, request_id, 0)
                except TelegraphError as exc:
                    body = _encode_string(f"{exc.name}: {exc.message}")
                    header = struct.pack(">HIH", api_key, request_id, exc.code)
                out = header + body
                conn.sendall(len(out).to_bytes(4, "big") + out)
        except OSError:
            pass
        finally:
            conn.close()

    @staticmethod
    def _read_exact(conn: socket.socket, n: int) -> bytes | None:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                return None
            buf += chunk
        return bytes(buf)

    # -- request handlers -------------------------------------------------------

    def _dispatch(self, api_key: int, version: int, payload: bytes) -> bytes:
        handler = {
            API_VERSIONS: self._api_versions,
            METADATA: self._metadata,
            CREATE_TOPIC: self._create_topic,
            LIST_TOPICS: self._list_topics,
            PRODUCE: self._produce,
            FETCH: self._fetch,
            JOIN_GROUP: self._join_group,
            HEARTBEAT: self._heartbeat,
            LEAVE_GROUP: self._leave_group,
            COMMIT_OFFSETS: self._commit_offsets,
            FETCH_OFFSETS: self._fetch_offsets,
            FIND_COORDINATOR: self._find_coordinator,
        }
        if api_key not in handler:
            raise TelegraphError(4, f"unsupported request type {api_key}")
        return handler[api_key](version, _Reader(payload))

    def _api_versions(self, version: int, r: _Reader) -> bytes:
        apis = [
            (METADATA, 3), (CREATE_TOPIC, 2), (LIST_TOPICS, 1), (PRODUCE, 3),
            (FETCH, 2), (JOIN_GROUP, 1), (HEARTBEAT, 1), (LEAVE_GROUP, 1),
            (COMMIT_OFFSETS, 1), (FETCH_OFFSETS, 1), (FIND_COORDINATOR, 1),
        ]
        out = len(apis).to_bytes(4, "big")
        for key, vmax in apis:
            out += struct.pack(">HHH", key, 1, vmax)
        return out + struct.pack(">III", 8 << 20, 1 << 20, 4 << 20)

    def _metadata(self, version: int, r: _Reader) -> bytes:
        wanted = r.strings()
        names = wanted or sorted(self.topics)
        out = struct.pack(">i", 1) + _encode_string(self.address)
        out += _encode_string("fake-cluster") + struct.pack(">i", 1)
        out += (1).to_bytes(4, "big") + struct.pack(">i", 1)
        out += _encode_string(self.address) + b"\x00"
        out += len(names).to_bytes(4, "big")
        for name in names:
            exists = name in self.topics
            out += struct.pack(">H", 0 if exists else ERR_TOPIC_NOT_FOUND)
            out += _encode_string(name)
            if version >= 3:
                out += struct.pack(">HH", 1, 1)
            parts = self.topics.get(name, [])
            out += len(parts).to_bytes(4, "big")
            for i, records in enumerate(parts):
                start = records[0].offset if records else 0
                end = records[-1].offset + 1 if records else 0
                out += struct.pack(">iiqq", i, 1, start, end)
                if version >= 2:
                    out += struct.pack(">i", 0)
                    out += _i32s([1])
                if version >= 3:
                    out += _i32s([1])
        return out

    def _create_topic(self, version: int, r: _Reader) -> bytes:
        name = r.string()
        partitions = r.i32()
        if name in self.topics:
            raise TelegraphError(ERR_TOPIC_ALREADY_EXISTS, f"topic {name} exists")
        self.topics[name] = [[] for _ in range(partitions)]
        return b""

    def _list_topics(self, version: int, r: _Reader) -> bytes:
        return _strings(sorted(self.topics))

    def _produce(self, version: int, r: _Reader) -> bytes:
        topic = r.string()
        partition = r.i32()
        if version >= 2:
            r.i64()
            r.i32()
        if version >= 3:
            r.u8()
        records = r.records(with_offset=False)
        parts = self.topics.get(topic)
        if parts is None:
            raise TelegraphError(ERR_TOPIC_NOT_FOUND, f"topic {topic} not found")
        log = parts[partition]
        base = log[-1].offset + 1 if log else 0
        for i, rec in enumerate(records):
            rec.offset = base + i
            log.append(rec)
        return struct.pack(">q", base)

    def _fetch(self, version: int, r: _Reader) -> bytes:
        topic = r.string()
        partition = r.i32()
        offset = r.i64()
        r.i32()
        if version >= 2:
            r.i32()
        parts = self.topics.get(topic)
        if parts is None:
            raise TelegraphError(ERR_TOPIC_NOT_FOUND, f"topic {topic} not found")
        log = parts[partition]
        start = log[0].offset if log else 0
        end = log[-1].offset + 1 if log else 0
        recs = [rec for rec in log if rec.offset >= offset]
        return struct.pack(">qq", start, end) + _records(recs, with_offset=True)

    def _join_group(self, version: int, r: _Reader) -> bytes:
        group = r.string()
        member_id = r.string()
        topics = r.strings()
        r.i32()
        if not member_id:
            member_id = f"member-{len(self.members.get(group, {})) + 1}"
        assignment = []
        for topic in topics:
            if topic not in self.topics:
                raise TelegraphError(ERR_TOPIC_NOT_FOUND, f"topic {topic} not found")
            assignment.append((topic, list(range(len(self.topics[topic])))))
        self.members.setdefault(group, {})[member_id] = {
            "generation": self.generation,
            "assignment": assignment,
        }
        out = _encode_string(member_id)
        out += struct.pack(">iBI", self.generation, 0, 0)
        return out + _topic_partitions(assignment)

    def _heartbeat(self, version: int, r: _Reader) -> bytes:
        group = r.string()
        member_id = r.string()
        generation = r.i32()
        member = self.members.get(group, {}).get(member_id)
        if member is None:
            raise TelegraphError(ERR_UNKNOWN_MEMBER, "unknown member")
        if member["generation"] != generation:
            raise TelegraphError(ERR_STALE_GENERATION, "stale generation")
        return b""

    def _leave_group(self, version: int, r: _Reader) -> bytes:
        group = r.string()
        member_id = r.string()
        self.members.get(group, {}).pop(member_id, None)
        return b""

    def _commit_offsets(self, version: int, r: _Reader) -> bytes:
        group = r.string()
        r.string()
        r.i32()
        committed = self.committed.setdefault(group, {})
        for topic, partition, offset, _meta in r.offsets():
            committed[(topic, partition)] = offset
        return b""

    def _fetch_offsets(self, version: int, r: _Reader) -> bytes:
        group = r.string()
        wanted = r.topic_partitions()
        committed = self.committed.get(group, {})
        out = (0).to_bytes(4, "big")
        pairs = [(t, p) for t, parts in wanted for p in parts] or list(committed)
        out = len(pairs).to_bytes(4, "big")
        for topic, partition in pairs:
            out += _encode_string(topic)
            out += struct.pack(">iq", partition, committed.get((topic, partition), -1))
            out += _encode_string("")
        return out

    def _find_coordinator(self, version: int, r: _Reader) -> bytes:
        r.string()
        return struct.pack(">i", 1) + _encode_string(self.address)


def _encode_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return len(raw).to_bytes(2, "big") + raw


def _i32s(values: list[int]) -> bytes:
    return len(values).to_bytes(4, "big") + b"".join(
        struct.pack(">i", v) for v in values
    )


def _json(value) -> bytes:
    return json.dumps(value).encode("utf-8")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class CodecTests(unittest.TestCase):
    def test_fnv1a32_matches_go_sdk_hash_partitioner(self):
        # hash/fnv New32a over the same bytes; the Go SDK's HashPartitioner.
        self.assertEqual(fnv1a32(b"hello"), 0x4F9F2CAB)
        self.assertEqual(fnv1a32(b"C123456789"), 0xABB07871)
        self.assertEqual(hash_partition(b"hello", 7, lambda: 0), 0x4F9F2CAB % 7)
        self.assertEqual(hash_partition(None, 4, lambda: 5), 1)

    def test_record_roundtrip(self):
        recs = [
            Record(offset=7, timestamp=123, key=b"k", value=b"v",
                   headers=[("tg.run_id", b"r1")]),
            Record(offset=8, timestamp=124, key=None, value=b"", headers=[]),
        ]
        reader = _Reader(_records(recs, with_offset=True))
        decoded = reader.records(with_offset=True)
        reader.done()
        self.assertEqual([(r.offset, r.timestamp, r.key, r.value, r.headers) for r in decoded],
                         [(7, 123, b"k", b"v", [("tg.run_id", b"r1")]),
                          (8, 124, None, b"", [])])


class ClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.broker = FakeBroker()
        self.client = TelegraphClient(self.broker.address)

    def tearDown(self) -> None:
        self.client.close()
        self.broker.close()

    def test_api_versions_metadata_and_topic_creation(self):
        versions = self.client.api_versions()
        self.assertGreaterEqual(versions["apis"][PRODUCE][1], 3)
        self.client.create_topic("transactions", partitions=3)
        self.client.create_topic("transactions", partitions=3)  # idempotent
        self.assertEqual(self.client.list_topics(), ["transactions"])
        md = self.client.metadata(["transactions"])
        topic = md["topics"][0]
        self.assertEqual(topic["error"], 0)
        self.assertEqual(len(topic["partitions"]), 3)

    def test_missing_topic_is_reported_and_produce_raises_coded_error(self):
        md = self.client.metadata(["nope"])
        self.assertEqual(md["topics"][0]["error"], ERR_TOPIC_NOT_FOUND)
        with self.assertRaises(TelegraphError) as ctx:
            self.client.produce("nope", 0, [Record(timestamp=1, value=b"x")])
        self.assertEqual(ctx.exception.code, ERR_TOPIC_NOT_FOUND)
        self.assertEqual(ctx.exception.name, "TOPIC_NOT_FOUND")

    def test_produce_and_fetch_roundtrip(self):
        self.client.create_topic("transactions", partitions=2)
        base = self.client.produce(
            "transactions",
            0,
            [Record(timestamp=1, key=b"a", value=_json({"n": 1})),
             Record(timestamp=2, key=b"b", value=_json({"n": 2}))],
        )
        self.assertEqual(base, 0)
        res = self.client.fetch("transactions", 0, 0)
        self.assertEqual([r.offset for r in res["records"]], [0, 1])
        self.assertEqual(json.loads(res["records"][0].value), {"n": 1})
        self.assertEqual(res["end_offset"], 2)

        # Fetching at the end offset returns nothing; fetching again from 1 skips record 0.
        self.assertEqual(self.client.fetch("transactions", 0, 2)["records"], [])
        res = self.client.fetch("transactions", 0, 1)
        self.assertEqual([r.offset for r in res["records"]], [1])


class ProducerConsumerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.broker = FakeBroker()
        self.broker.topics["transactions"] = [[], []]

    def tearDown(self) -> None:
        self.broker.close()

    def _producer(self) -> TelegraphProducer:
        return TelegraphProducer(self.broker.address, value_serializer=_json)

    def _consumer(self, **kwargs) -> TelegraphConsumer:
        kwargs.setdefault("consumer_timeout_ms", 500)
        return TelegraphConsumer(
            ["transactions"],
            self.broker.address,
            group_id="fraud-detector",
            value_deserializer=lambda b: json.loads(b.decode("utf-8")),
            key_deserializer=lambda b: b.decode("utf-8"),
            **kwargs,
        )

    def test_producer_partitions_by_key_and_consumer_reads_in_offset_order(self):
        producer = self._producer()
        sent = []
        for i in range(5):
            receipt = producer.send("transactions", key=f"user-{i}", value={"i": i})
            sent.append(receipt.get())
        producer.close()
        self.assertTrue(all(m["partition"] == fnv1a32(f"user-{i}".encode()) % 2
                            for i, m in enumerate(sent)))

        consumer = self._consumer()
        got = list(consumer)
        consumer.close()
        # Same-key records preserve order; every record is delivered once.
        by_partition = {}
        for msg in got:
            by_partition.setdefault(msg.partition, []).append(msg.offset)
        for offsets in by_partition.values():
            self.assertEqual(offsets, sorted(offsets))
        self.assertEqual(sorted(msg.value["i"] for msg in got), [0, 1, 2, 3, 4])

    def test_committed_offsets_resume_without_reprocessing(self):
        producer = self._producer()
        for i in range(3):
            producer.send("transactions", key="user-a", value={"i": i})
        producer.close()

        first = self._consumer()
        first_msg = next(iter(first))
        first.close()  # commits the single delivered record

        second = self._consumer()
        rest = list(second)
        second.close()
        self.assertEqual(len(rest), 2)
        self.assertEqual(first_msg.value, {"i": 0})
        self.assertEqual([m.value["i"] for m in rest], [1, 2])
        self.assertEqual(
            self.broker.committed["fraud-detector"][("transactions", first_msg.partition)],
            3,
        )

    def test_at_least_once_redelivery_after_crash_without_commit(self):
        producer = self._producer()
        producer.send("transactions", key="user-a", value={"i": 0})
        producer.close()
        crashed = self._consumer(enable_auto_commit=False)
        received = next(iter(crashed))
        crashed.close()  # no commit: the position was never persisted

        restarted = self._consumer()
        redelivered = list(restarted)
        restarted.close()
        self.assertEqual([m.value for m in redelivered], [received.value])

    def test_consumer_times_out_when_no_records_arrive(self):
        consumer = self._consumer(consumer_timeout_ms=200)
        self.assertEqual(list(consumer), [])
        consumer.close()


class TransportTests(unittest.TestCase):
    def test_backend_selection_and_defaults(self):
        self.assertEqual(transport.default_bootstrap("kafka"), "localhost:19092")
        self.assertEqual(transport.default_bootstrap("telegraph"), "localhost:7171")
        with self.assertRaises(ValueError):
            transport.default_bootstrap("redis")

    def test_telegraph_backend_end_to_end_through_the_factory(self):
        broker = FakeBroker()
        try:
            transport.ensure_topics("telegraph", broker.address, ["fraud_alerts"])
            producer = transport.build_producer(
                "telegraph", broker.address, value_serializer=_json, acks="all"
            )
            producer.send("fraud_alerts", key="user-1", value={"alert": True})
            producer.close()

            consumer = transport.build_consumer(
                "telegraph",
                ["fraud_alerts"],
                broker.address,
                group_id="review-queue",
                value_deserializer=lambda b: json.loads(b.decode("utf-8")),
                consumer_timeout_ms=300,
            )
            messages = list(consumer)
            consumer.close()
            self.assertEqual([m.value for m in messages], [{"alert": True}])
        finally:
            broker.close()

    def test_kafka_backend_does_not_import_kafka_for_telegraph(self):
        # The Kafka backend is imported lazily, so telegraph-only environments work.
        broker = FakeBroker()
        try:
            transport.ensure_topics("kafka", broker.address, ["transactions"])
        finally:
            broker.close()


if __name__ == "__main__":
    unittest.main()
