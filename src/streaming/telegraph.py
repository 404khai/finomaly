"""
Minimal Telegraph protocol v1 client (standard library only).

Telegraph is a partitioned, replicating log broker with its own binary wire
protocol over TCP (big-endian frames); it does not speak the Kafka wire
protocol and ships no Python SDK. This module is the client finomaly needs to
run its streaming path on Telegraph: just the request types the pipeline uses
(metadata, topic creation, produce, fetch, consumer groups).

The wire layout follows the Telegraph protocol specification. Each request is
answered on one connection in order, so requests are sent one at a time.

Semantics the caller must know:

* PRODUCE acknowledges only after the records are fsynced on the leader
  (``acks=1``) or on every in-sync replica (``acks=-1``, the default here).
* Partitions are chosen by the client, not the broker. ``hash_partition``
  matches the Go SDK's HashPartitioner (FNV-1a 32-bit of the key modulo the
  partition count), so producers written in either language agree on the
  partition for a given key.
* Delivery is at-least-once: a consumer that crashes between processing a
  record and committing its offset sees that record again.
"""
from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

# Request types (protocol v1).
API_VERSIONS = 0
METADATA = 1
CREATE_TOPIC = 2
DELETE_TOPIC = 3
LIST_TOPICS = 4
PRODUCE = 5
FETCH = 6
JOIN_GROUP = 7
HEARTBEAT = 8
LEAVE_GROUP = 9
COMMIT_OFFSETS = 10
FETCH_OFFSETS = 11
FIND_COORDINATOR = 16

# Error codes used below (the full catalog is in the Telegraph docs).
ERR_NONE = 0
ERR_TOPIC_NOT_FOUND = 9
ERR_TOPIC_ALREADY_EXISTS =10
ERR_REBALANCE_IN_PROGRESS = 18
ERR_UNKNOWN_MEMBER = 19
ERR_STALE_GENERATION = 20
ERR_PARTITION_NOT_ASSIGNED = 21
ERR_GROUP_NOT_FOUND = 22
ERR_NOT_LEADER_FOR_PARTITION = 25
ERR_NOT_CONTROLLER = 26
ERR_NOT_COORDINATOR = 27
ERR_AUTHENTICATION_REQUIRED = 35

_ERROR_NAMES = {
    ERR_TOPIC_NOT_FOUND: "TOPIC_NOT_FOUND",
    ERR_TOPIC_ALREADY_EXISTS: "TOPIC_ALREADY_EXISTS",
    ERR_REBALANCE_IN_PROGRESS: "REBALANCE_IN_PROGRESS",
    ERR_UNKNOWN_MEMBER: "UNKNOWN_MEMBER",
    ERR_STALE_GENERATION: "STALE_GENERATION",
    ERR_PARTITION_NOT_ASSIGNED: "PARTITION_NOT_ASSIGNED",
    ERR_GROUP_NOT_FOUND: "GROUP_NOT_FOUND",
    ERR_NOT_LEADER_FOR_PARTITION: "NOT_LEADER_FOR_PARTITION",
    ERR_NOT_CONTROLLER: "NOT_CONTROLLER",
    ERR_NOT_COORDINATOR: "NOT_COORDINATOR",
    ERR_AUTHENTICATION_REQUIRED: "AUTHENTICATION_REQUIRED",
}

_ROUTING_ERRORS = (
    ERR_NOT_LEADER_FOR_PARTITION,
    ERR_NOT_CONTROLLER,
    ERR_NOT_COORDINATOR,
)
_REJOIN_ERRORS = (
    ERR_REBALANCE_IN_PROGRESS,
    ERR_UNKNOWN_MEMBER,
    ERR_STALE_GENERATION,
    ERR_PARTITION_NOT_ASSIGNED,
)


class TelegraphError(RuntimeError):
    """A broker answered a request with a non-zero error code."""

    def __init__(self, code: int, message: str) -> None:
        self.code = code
        self.name = _ERROR_NAMES.get(code, f"ERROR_{code}")
        self.message = message
        super().__init__(f"{self.name} ({code}): {message}")


@dataclass
class Record:
    """One record on the log. ``key`` and ``value`` are raw bytes."""

    offset: int = -1
    timestamp: int = 0
    key: bytes | None = None
    value: bytes | None = None
    headers: list[tuple[str, bytes | None]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Primitive codecs (big-endian, as documented in the protocol spec)
# ---------------------------------------------------------------------------

def _string(s: str) -> bytes:
    raw = s.encode("utf-8")
    if len(raw) > 0xFFFF:
        raise ValueError(f"string too long for the wire format ({len(raw)} bytes)")
    return len(raw).to_bytes(2, "big") + raw


def _bytes(v: bytes | None) -> bytes:
    if v is None:
        return (0xFFFFFFFF).to_bytes(4, "big")
    return len(v).to_bytes(4, "big") + v


def _strings(values: Iterable[str]) -> bytes:
    items = list(values)
    out = len(items).to_bytes(4, "big")
    return out + b"".join(_string(v) for v in items)


def _topic_partitions(tps: Iterable[tuple[str, list[int]]]) -> bytes:
    items = list(tps)
    out = len(items).to_bytes(4, "big")
    for topic, parts in items:
        out += _string(topic) + len(parts).to_bytes(4, "big")
        out += b"".join(p.to_bytes(4, "big", signed=True) for p in parts)
    return out


def _records(records: Iterable[Record], with_offset: bool) -> bytes:
    recs = list(records)
    out = len(recs).to_bytes(4, "big")
    for r in recs:
        if with_offset:
            out += r.offset.to_bytes(8, "big", signed=True)
        out += r.timestamp.to_bytes(8, "big", signed=True)
        out += _bytes(r.key) + _bytes(r.value)
        out += len(r.headers).to_bytes(2, "big")
        for k, v in r.headers:
            out += _string(k) + _bytes(v)
    return out


def _offsets(offsets: Iterable[tuple[str, int, int, str]]) -> bytes:
    items = list(offsets)
    out = len(items).to_bytes(4, "big")
    for topic, partition, offset, metadata in items:
        out += _string(topic)
        out += partition.to_bytes(4, "big", signed=True)
        out += offset.to_bytes(8, "big", signed=True)
        out += _string(metadata)
    return out


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def _take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise ValueError("malformed Telegraph response: truncated payload")
        chunk = self.data[self.pos : self.pos + n]
        self.pos += n
        return chunk

    def u8(self) -> int:
        return self._take(1)[0]

    def u16(self) -> int:
        return int.from_bytes(self._take(2), "big")

    def u32(self) -> int:
        return int.from_bytes(self._take(4), "big")

    def i32(self) -> int:
        return int.from_bytes(self._take(4), "big", signed=True)

    def i64(self) -> int:
        return int.from_bytes(self._take(8), "big", signed=True)

    def string(self) -> str:
        return self._take(self.u16()).decode("utf-8")

    def bytes(self) -> bytes | None:
        n = self.i32()
        if n == -1:
            return None
        if n < 0:
            raise ValueError(f"malformed Telegraph response: negative bytes length {n}")
        return self._take(n)

    def strings(self) -> list[str]:
        return [self.string() for _ in range(self.u32())]

    def i32s(self) -> list[int]:
        return [self.i32() for _ in range(self.u32())]

    def topic_partitions(self) -> list[tuple[str, list[int]]]:
        out = []
        for _ in range(self.u32()):
            topic = self.string()
            out.append((topic, self.i32s()))
        return out

    def records(self, with_offset: bool) -> list[Record]:
        recs = []
        for _ in range(self.u32()):
            offset = self.i64() if with_offset else -1
            timestamp = self.i64()
            key = self.bytes()
            value = self.bytes()
            headers = [(self.string(), self.bytes()) for _ in range(self.u16())]
            recs.append(Record(offset, timestamp, key, value, headers))
        return recs

    def offsets(self) -> list[tuple[str, int, int, str]]:
        out = []
        for _ in range(self.u32()):
            topic = self.string()
            partition = self.i32()
            offset = self.i64()
            out.append((topic, partition, offset, self.string()))
        return out

    def done(self) -> None:
        if self.pos != len(self.data):
            raise ValueError(
                f"malformed Telegraph response: {len(self.data) - self.pos} trailing bytes"
            )


def fnv1a32(data: bytes) -> int:
    """FNV-1a 32-bit hash; matches the Go SDK's HashPartitioner."""
    h = 0x811C9DC5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def hash_partition(key: bytes | None, partitions: int, round_robin: Callable[[], int]) -> int:
    """Map a key to a partition; nil keys are spread round-robin."""
    if key is None:
        return round_robin() % partitions
    return fnv1a32(key) % partitions


# ---------------------------------------------------------------------------
# Connection: one TCP socket, one request in flight
# ---------------------------------------------------------------------------

class _Connection:
    def __init__(self, address: str, timeout: float) -> None:
        host, sep, port = address.rpartition(":")
        if not sep or not host:
            raise ValueError(f"invalid Telegraph address {address!r}; expected host:port")
        self.address = address
        self.timeout = timeout
        self.sock = socket.create_connection((host, int(port)), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if timeout > 0:
            self.sock.settimeout(timeout)
        self._next_id = 1
        self._lock = threading.Lock()

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError(f"Telegraph connection to {self.address} closed")
            buf += chunk
        return bytes(buf)

    def request(self, api_key: int, version: int, payload: bytes) -> bytes:
        with self._lock:
            request_id = self._next_id
            self._next_id = (self._next_id + 1) & 0xFFFFFFFF or 1
            body = (
                version.to_bytes(2, "big")
                + api_key.to_bytes(2, "big")
                + request_id.to_bytes(4, "big")
                + (0).to_bytes(2, "big")
                + payload
            )
            try:
                self.sock.sendall(len(body).to_bytes(4, "big") + body)
                length = int.from_bytes(self._read_exact(4), "big")
                frame = self._read_exact(length)
            except OSError as exc:
                self.close()
                raise ConnectionError(
                    f"Telegraph request to {self.address} failed: {exc}"
                ) from exc
            if len(frame) < 8:
                self.close()
                raise ValueError("malformed Telegraph response: short frame")
            resp_type = int.from_bytes(frame[0:2], "big")
            resp_id = int.from_bytes(frame[2:6], "big")
            error_code = int.from_bytes(frame[6:8], "big")
            body = frame[8:]
            if resp_id != request_id:
                self.close()
                raise ValueError(
                    f"Telegraph response id {resp_id} does not match request {request_id}"
                )
            if resp_type != api_key:
                self.close()
                raise ValueError(
                    f"Telegraph response type {resp_type} does not match request type {api_key}"
                )
            if error_code != ERR_NONE:
                reader = _Reader(body)
                message = reader.string()
                raise TelegraphError(error_code, message)
            return body


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class TelegraphClient:
    """A small Telegraph client: routing, produce, fetch and consumer groups."""

    def __init__(self, bootstrap: str | Iterable[str], timeout: float = 10.0) -> None:
        if isinstance(bootstrap, str):
            self.bootstrap = [bootstrap]
        else:
            self.bootstrap = list(bootstrap)
        if not self.bootstrap:
            raise ValueError("at least one Telegraph broker address is required")
        self.timeout = timeout
        self._conns: dict[str, _Connection] = {}
        self._brokers: dict[int, str] = {}
        self._controller: int | None = None
        self._leaders: dict[tuple[str, int], str] = {}
        self._coordinators: dict[str, str] = {}
        self._topic_partitions: dict[str, int] = {}
        self._rr = 0

    # -- connections ---------------------------------------------------------

    def _conn(self, address: str | None = None) -> _Connection:
        addr = address or self.bootstrap[0]
        conn = self._conns.get(addr)
        if conn is None:
            for candidate in [addr, *self.bootstrap] if address is None else [addr]:
                try:
                    conn = _Connection(candidate, self.timeout)
                    self._conns[candidate] = conn
                    return conn
                except OSError:
                    continue
            raise ConnectionError(
                f"could not connect to Telegraph broker(s) {self.bootstrap}"
            )
        return conn

    def close(self) -> None:
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()

    def _raw_call(self, api_key: int, version: int, payload: bytes, address: str | None) -> bytes:
        last: Exception | None = None
        addresses = [address] if address else list(self.bootstrap)
        for addr in addresses:
            try:
                return self._conn(addr).request(api_key, version, payload)
            except ConnectionError as exc:
                last = exc
                stale = self._conns.pop(addr, None)
                if stale is not None and addr != address:
                    stale.close()
        raise ConnectionError(str(last) if last else "no Telegraph broker reachable")

    # -- metadata / topics -----------------------------------------------------

    def api_versions(self) -> dict[str, Any]:
        body = self._raw_call(API_VERSIONS, 1, b"", None)
        r = _Reader(body)
        apis = {}
        for _ in range(r.u32()):
            key, vmin, vmax = r.u16(), r.u16(), r.u16()
            apis[key] = (vmin, vmax)
        out = {
            "apis": apis,
            "max_frame_bytes": r.u32(),
            "max_record_bytes": r.u32(),
            "max_fetch_bytes": r.u32(),
        }
        r.done()
        return out

    def metadata(self, topics: Iterable[str] | None = None, address: str | None = None) -> dict[str, Any]:
        """METADATA v3. ``topics=None`` asks for every topic."""
        wanted = None if topics is None else list(topics)
        body = self._raw_call(METADATA, 3, _strings(wanted or []), address)
        r = _Reader(body)
        out: dict[str, Any] = {
            "broker_id": r.i32(),
            "address": r.string(),
            "cluster_id": r.string(),
            "controller_id": r.i32(),
            "brokers": [],
            "topics": [],
        }
        for _ in range(r.u32()):
            broker = {"id": r.i32(), "address": r.string(), "fenced": bool(r.u8())}
            out["brokers"].append(broker)
            self._brokers[broker["id"]] = broker["address"]
        if out["controller_id"] >= 0:
            self._controller = out["controller_id"]
        for _ in range(r.u32()):
            topic = {
                "error": r.u16(),
                "name": r.string(),
                "replication_factor": r.u16(),
                "min_insync_replicas": r.u16(),
                "partitions": [],
            }
            for _ in range(r.u32()):
                part = {
                    "partition": r.i32(),
                    "leader": r.i32(),
                    "start_offset": r.i64(),
                    "end_offset": r.i64(),
                    "leader_epoch": r.i32(),
                    "replicas": r.i32s(),
                    "isr": r.i32s(),
                }
                topic["partitions"].append(part)
                leader_addr = self._brokers.get(part["leader"])
                if (
                    leader_addr
                    and topic["error"] == ERR_NONE
                    and (wanted is None or topic["name"] in wanted)
                ):
                    self._leaders[(topic["name"], part["partition"])] = leader_addr
            if topic["error"] == ERR_NONE:
                self._topic_partitions[topic["name"]] = len(topic["partitions"])
            out["topics"].append(topic)
        r.done()
        return out

    def _refresh_topic(self, topic: str) -> None:
        md = self.metadata([topic])
        if md["topics"] and md["topics"][0]["error"] != ERR_NONE:
            raise TelegraphError(md["topics"][0]["error"], f"metadata for topic {topic!r}")

    def create_topic(
        self,
        name: str,
        partitions: int = 1,
        replication_factor: int = 1,
        min_insync_replicas: int = 1,
    ) -> None:
        """Create a topic; a no-op when it already exists."""
        payload = (
            _string(name)
            + partitions.to_bytes(4, "big", signed=True)
            + replication_factor.to_bytes(2, "big")
            + min_insync_replicas.to_bytes(2, "big")
        )
        addr = self._controller_address()
        try:
            self._raw_call(CREATE_TOPIC, 2, payload, addr)
        except TelegraphError as exc:
            if exc.code == ERR_TOPIC_ALREADY_EXISTS:
                return
            raise

    def list_topics(self) -> list[str]:
        body = self._raw_call(LIST_TOPICS, 1, b"", None)
        r = _Reader(body)
        out = r.strings()
        r.done()
        return out

    def delete_topic(self, name: str) -> None:
        self._raw_call(DELETE_TOPIC, 1, _string(name), self._controller_address())

    def _controller_address(self) -> str | None:
        if self._controller is None:
            try:
                self.metadata()
            except TelegraphError:
                pass
        if self._controller is not None:
            return self._brokers.get(self._controller)
        return None

    # -- produce / fetch -------------------------------------------------------

    def partition_count(self, topic: str) -> int:
        n = self._topic_partitions.get(topic)
        if n is None:
            self._refresh_topic(topic)
            n = self._topic_partitions[topic]
        return n

    def _leader_address(self, topic: str, partition: int) -> str | None:
        addr = self._leaders.get((topic, partition))
        if addr is None:
            self._refresh_topic(topic)
            addr = self._leaders.get((topic, partition))
        return addr

    def hash_partition(self, topic: str, key: bytes | None) -> int:
        count = self.partition_count(topic)
        self._rr += 1
        return hash_partition(key, count, lambda: self._rr)

    def produce(
        self,
        topic: str,
        partition: int,
        records: list[Record],
        acks: int = -1,
    ) -> int:
        """Append records to one partition and return the base offset."""
        payload = (
            _string(topic)
            + partition.to_bytes(4, "big", signed=True)
            + (-1).to_bytes(8, "big", signed=True)  # producer id: idempotence off
            + (0).to_bytes(4, "big", signed=True)
            + acks.to_bytes(1, "big", signed=True)
            + _records(records, with_offset=False)
        )
        for attempt in range(2):
            addr = self._leader_address(topic, partition)
            try:
                body = self._raw_call(PRODUCE, 3, payload, addr)
                r = _Reader(body)
                base = r.i64()
                r.done()
                return base
            except TelegraphError as exc:
                if exc.code in _ROUTING_ERRORS and attempt == 0:
                    self._leaders.pop((topic, partition), None)
                    self._refresh_topic(topic)
                    continue
                raise
        raise RuntimeError("unreachable")

    def fetch(
        self,
        topic: str,
        partition: int,
        offset: int,
        max_bytes: int = 1 << 20,
        max_wait_ms: int = 0,
    ) -> dict[str, Any]:
        """Read records from one partition; ``max_wait_ms > 0`` long-polls."""
        payload = (
            _string(topic)
            + partition.to_bytes(4, "big", signed=True)
            + offset.to_bytes(8, "big", signed=True)
            + max_bytes.to_bytes(4, "big", signed=True)
            + max_wait_ms.to_bytes(4, "big", signed=True)
        )
        for attempt in range(2):
            addr = self._leader_address(topic, partition)
            try:
                body = self._raw_call(FETCH, 2, payload, addr)
                r = _Reader(body)
                out = {
                    "start_offset": r.i64(),
                    "end_offset": r.i64(),
                    "records": r.records(with_offset=True),
                }
                r.done()
                return out
            except TelegraphError as exc:
                if exc.code in _ROUTING_ERRORS and attempt == 0:
                    self._leaders.pop((topic, partition), None)
                    self._refresh_topic(topic)
                    continue
                raise
        raise RuntimeError("unreachable")

    # -- consumer groups -------------------------------------------------------

    def _coordinator_address(self, group: str) -> str | None:
        addr = self._coordinators.get(group)
        if addr:
            return addr
        body = self._raw_call(FIND_COORDINATOR, 1, _string(group), None)
        r = _Reader(body)
        _broker_id = r.i32()
        addr = r.string()
        r.done()
        self._coordinators[group] = addr
        return addr

    def _group_call(self, group: str, api_key: int, payload: bytes) -> bytes:
        for attempt in range(2):
            addr = self._coordinator_address(group)
            try:
                return self._raw_call(api_key, 1, payload, addr)
            except TelegraphError as exc:
                if exc.code in _ROUTING_ERRORS and attempt == 0:
                    self._coordinators.pop(group, None)
                    continue
                raise
        raise RuntimeError("unreachable")

    def join_group(
        self,
        group: str,
        member_id: str,
        topics: list[str],
        session_timeout_ms: int = 10_000,
    ) -> dict[str, Any]:
        payload = (
            _string(group)
            + _string(member_id)
            + _strings(topics)
            + session_timeout_ms.to_bytes(4, "big", signed=True)
        )
        body = self._group_call(group, JOIN_GROUP, payload)
        r = _Reader(body)
        out = {
            "member_id": r.string(),
            "generation": r.i32(),
            "status": r.u8(),
            "retry_after_ms": r.i32(),
            "assignment": r.topic_partitions(),
        }
        r.done()
        return out

    def heartbeat(self, group: str, member_id: str, generation: int) -> None:
        payload = (
            _string(group)
            + _string(member_id)
            + generation.to_bytes(4, "big", signed=True)
        )
        self._group_call(group, HEARTBEAT, payload)

    def leave_group(self, group: str, member_id: str) -> None:
        payload = _string(group) + _string(member_id)
        self._group_call(group, LEAVE_GROUP, payload)

    def commit_offsets(
        self,
        group: str,
        member_id: str,
        generation: int,
        offsets: list[tuple[str, int, int, str]],
    ) -> None:
        """Commit ``(topic, partition, next_offset, metadata)`` positions."""
        payload = (
            _string(group)
            + _string(member_id)
            + generation.to_bytes(4, "big", signed=True)
            + _offsets(offsets)
        )
        self._group_call(group, COMMIT_OFFSETS, payload)

    def fetch_offsets(
        self,
        group: str,
        partitions: Iterable[tuple[str, list[int]]] | None = None,
    ) -> list[tuple[str, int, int, str]]:
        payload = _string(group) + _topic_partitions(partitions or [])
        body = self._group_call(group, FETCH_OFFSETS, payload)
        r = _Reader(body)
        out = r.offsets()
        r.done()
        return out


# ---------------------------------------------------------------------------
# Kafka-shaped producer / consumer façades
# ---------------------------------------------------------------------------

class _SendReceipt:
    """Result of ``send``; ``get`` returns the record metadata."""

    def __init__(self, topic: str, partition: int, offset: int) -> None:
        self.topic = topic
        self.partition = partition
        self.offset = offset

    def get(self, timeout: float | None = None) -> dict[str, Any]:
        return {"topic": self.topic, "partition": self.partition, "offset": self.offset}


class TelegraphProducer:
    """Publishes serialized values to Telegraph; mirrors KafkaProducer's calls.

    ``send`` is synchronous: it returns once the broker has acknowledged the
    record, so ``flush`` has nothing left to do.
    """

    def __init__(
        self,
        bootstrap: str,
        value_serializer: Callable[[Any], bytes] | None = None,
        key_serializer: Callable[[Any], bytes] | None = None,
        acks: int = -1,
        client: TelegraphClient | None = None,
    ) -> None:
        self._owns_client = client is None
        self._client = client or TelegraphClient(bootstrap)
        self._value_serializer = value_serializer
        self._key_serializer = key_serializer
        self.acks = acks

    def send(self, topic: str, value: Any = None, key: Any = None) -> _SendReceipt:
        raw_key = None
        if key is not None:
            raw_key = (
                self._key_serializer(key)
                if self._key_serializer is not None
                else (key.encode("utf-8") if isinstance(key, str) else bytes(key))
            )
        raw_value = (
            self._value_serializer(value)
            if self._value_serializer is not None
            else value
        )
        if raw_value is None:
            raw_value = b""
        if not isinstance(raw_value, (bytes, bytearray)):
            raise TypeError("value_serializer must return bytes")
        partition = self._client.hash_partition(topic, raw_key)
        record = Record(
            timestamp=int(time.time() * 1000),
            key=raw_key,
            value=bytes(raw_value),
        )
        base_offset = self._client.produce(topic, partition, [record], acks=self.acks)
        return _SendReceipt(topic, partition, base_offset)

    def flush(self, timeout: float | None = None) -> None:
        return None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


@dataclass
class _Message:
    topic: str
    partition: int
    offset: int
    timestamp: int
    key: Any
    value: Any


class TelegraphConsumer:
    """A single consumer-group member over Telegraph; mirrors KafkaConsumer.

    Joins ``group_id``, is assigned a share of ``topics``' partitions, resumes
    from the group's committed offsets (or the start of each partition), and
    commits the shared/owned position after records are handed out. A crash
    before the commit replays the record: delivery is at-least-once.
    """

    def __init__(
        self,
        topics: list[str] | str,
        bootstrap: str,
        group_id: str,
        value_deserializer: Callable[[bytes], Any] | None = None,
        key_deserializer: Callable[[bytes], Any] | None = None,
        session_timeout_ms: int = 10_000,
        auto_offset_reset: str = "earliest",
        enable_auto_commit: bool = True,
        consumer_timeout_ms: int = 60_000,
        max_poll_records: int = 100,
        client: TelegraphClient | None = None,
    ) -> None:
        self.topics = [topics] if isinstance(topics, str) else list(topics)
        self.bootstrap = bootstrap
        self.group_id = group_id
        self._value_deserializer = value_deserializer
        self._key_deserializer = key_deserializer
        self.session_timeout_ms = session_timeout_ms
        self.auto_offset_reset = auto_offset_reset
        self.enable_auto_commit = enable_auto_commit
        self.consumer_timeout_ms = consumer_timeout_ms
        self.max_poll_records = max_poll_records

        self._owns_client = client is None
        self._client = client or TelegraphClient(bootstrap)
        self._heartbeat_interval = max(session_timeout_ms / 3000.0, 0.2)
        self._stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._member_id = ""
        self._generation = -1
        self._need_rejoin = False
        self._positions: dict[tuple[str, int], int] = {}
        self._assigned: list[tuple[str, int]] = []
        self._next = 0
        self._last_heartbeat_ok = time.monotonic()
        self._closed = False
        self._pending_commit: dict[tuple[str, int], int] = {}
        self._last_message_at = time.monotonic()

        self._ensure_topics()
        self._rejoin()

    # -- setup -----------------------------------------------------------------

    def _ensure_topics(self) -> None:
        for topic in self.topics:
            md = self._client.metadata([topic])
            if md["topics"] and md["topics"][0]["error"] == ERR_TOPIC_NOT_FOUND:
                self._client.create_topic(topic)

    def _rejoin(self) -> None:
        """Join until assigned, then reset positions to committed offsets."""
        self._need_rejoin = False
        consecutive_unknown = 0
        while True:
            try:
                resp = self._client.join_group(
                    self.group_id,
                    self._member_id,
                    self.topics,
                    self.session_timeout_ms,
                )
            except TelegraphError as exc:
                if exc.code == ERR_UNKNOWN_MEMBER:
                    self._member_id = ""
                    consecutive_unknown += 1
                    if consecutive_unknown > 3:
                        raise
                    continue
                raise
            except ConnectionError:
                time.sleep(1.0)
                continue
            self._member_id = resp["member_id"]
            if resp["status"] == 0:
                self._generation = resp["generation"]
                self._adopt(resp["assignment"])
                break
            time.sleep(max(resp["retry_after_ms"], 10) / 1000.0)
        self._start_heartbeat()

    def _adopt(self, assignment: list[tuple[str, list[int]]]) -> None:
        assigned: list[tuple[str, int]] = []
        for topic, parts in assignment:
            for p in parts:
                assigned.append((topic, p))
        self._assigned = sorted(assigned)
        self._next = 0
        self._positions = {}
        self._pending_commit = {}
        if not self._assigned:
            return
        committed = self._client.fetch_offsets(
            self.group_id,
            [(t, [p for tt, p in self._assigned if tt == t])
             for t in sorted({t for t, _ in self._assigned})],
        )
        for topic, partition, offset, _meta in committed:
            if offset >= 0:
                self._positions[(topic, partition)] = offset
        missing = [tp for tp in self._assigned if tp not in self._positions]
        topics_to_refresh = sorted({topic for topic, _ in missing})
        if topics_to_refresh:
            md = self._client.metadata(topics_to_refresh)
            starts: dict[tuple[str, int], int] = {}
            for topic in md["topics"]:
                for p in topic["partitions"]:
                    starts[(topic["name"], p["partition"])] = (
                        p["end_offset"] if self.auto_offset_reset == "latest" else p["start_offset"]
                    )
            for tp in missing:
                self._positions[tp] = starts.get(tp, 0)

    def _start_heartbeat(self) -> None:
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            return
        self._stop.clear()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, name="telegraph-heartbeat", daemon=True
        )
        self._heartbeat_thread.start()

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self._heartbeat_interval):
            if self._need_rejoin or self._closed:
                continue
            try:
                self._client.heartbeat(self.group_id, self._member_id, self._generation)
            except TelegraphError as exc:
                if exc.code in _REJOIN_ERRORS:
                    if exc.code == ERR_UNKNOWN_MEMBER:
                        self._member_id = ""
                    self._need_rejoin = True
                continue
            except ConnectionError:
                continue
            self._last_heartbeat_ok = time.monotonic()

    def _fenced(self) -> bool:
        return self._need_rejoin or (
            time.monotonic() - self._last_heartbeat_ok > self.session_timeout_ms / 1000.0
        )

    # -- consuming ---------------------------------------------------------------

    def _commit_pending(self) -> None:
        if not self.enable_auto_commit or not self._pending_commit:
            return
        offsets = [
            (topic, partition, offset, "")
            for (topic, partition), offset in self._pending_commit.items()
        ]
        try:
            self._client.commit_offsets(
                self.group_id, self._member_id, self._generation, offsets
            )
        except TelegraphError as exc:
            if exc.code in _REJOIN_ERRORS:
                if exc.code == ERR_UNKNOWN_MEMBER:
                    self._member_id = ""
                self._need_rejoin = True
                return
            raise
        self._pending_commit.clear()

    def getmany(self, timeout_ms: int = 500) -> list[_Message]:
        """Fetch the next batch of records from the owned partitions."""
        while True:
            self._commit_pending()
            if self._fenced():
                self._rejoin()
                continue
            if not self._assigned:
                return []
            out: list[_Message] = []
            for i in range(len(self._assigned)):
                idx = (self._next + i) % len(self._assigned)
                topic, partition = self._assigned[idx]
                offset = self._positions.get((topic, partition), 0)
                wait_ms = timeout_ms if i == len(self._assigned) - 1 and not out else 0
                try:
                    res = self._client.fetch(topic, partition, offset, max_wait_ms=wait_ms)
                except TelegraphError as exc:
                    if exc.code in _REJOIN_ERRORS:
                        if exc.code == ERR_UNKNOWN_MEMBER:
                            self._member_id = ""
                        self._need_rejoin = True
                        break
                    if exc.code == ERR_TOPIC_NOT_FOUND:
                        return []
                    raise
                for rec in res["records"]:
                    self._positions[(topic, partition)] = rec.offset + 1
                    value = rec.value
                    key = rec.key
                    if self._value_deserializer is not None and value is not None:
                        value = self._value_deserializer(value)
                    if self._key_deserializer is not None and key is not None:
                        key = self._key_deserializer(key)
                    out.append(
                        _Message(
                            topic=topic,
                            partition=partition,
                            offset=rec.offset,
                            timestamp=rec.timestamp,
                            key=key,
                            value=value,
                        )
                    )
                    if len(out) >= self.max_poll_records:
                        break
                if out:
                    self._next = idx
                    self._last_message_at = time.monotonic()
                    return out
                if self._fenced():
                    break
            if self._fenced():
                self._rejoin()
                continue
            if out:
                return out
            if self.consumer_timeout_ms is not None and (
                time.monotonic() - self._last_message_at
            ) * 1000.0 >= self.consumer_timeout_ms:
                return []

    def __iter__(self) -> Iterator[_Message]:
        self._last_message_at = time.monotonic()
        while not self._closed:
            batch = self.getmany(timeout_ms=min(1000, self.consumer_timeout_ms or 1000))
            if not batch:
                if self.consumer_timeout_ms is not None and (
                    time.monotonic() - self._last_message_at
                ) * 1000.0 >= self.consumer_timeout_ms:
                    return
                continue
            for msg in batch:
                self._pending_commit[(msg.topic, msg.partition)] = msg.offset + 1
                yield msg

    def commit(self, offsets: dict[tuple[str, int], int] | None = None) -> None:
        if offsets:
            for tp, off in offsets.items():
                self._positions[tp] = off
                self._pending_commit[tp] = off
        self._commit_pending()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._commit_pending()
        finally:
            self._stop.set()
            if self._heartbeat_thread is not None:
                self._heartbeat_thread.join(timeout=2.0)
            try:
                if self._member_id:
                    self._client.leave_group(self.group_id, self._member_id)
            except Exception:
                pass
            if self._owns_client:
                self._client.close()
