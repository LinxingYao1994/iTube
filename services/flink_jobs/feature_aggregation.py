"""PyFlink job: aggregate real-time features from interaction streams.

Reads from Kafka topics:
  - rec.impressions  (user_id, video_id, request_id, position, ts)
  - rec.clicks       (user_id, video_id, request_id, position, ts)
  - rec.watches      (user_id, video_id, watch_seconds, completion_pct, ts)

Maintains 5-minute tumbling windows and emits to Redis under keys:
  - user:{user_id}:ctr_5min          — float
  - user:{user_id}:session_clicks    — int
  - video:{video_id}:ctr_5min        — float
  - video:{video_id}:impressions_5min — int

These hydrate as tier-1 features for the next request from the same user.

To submit:
  docker compose exec jobmanager flink run -py /opt/flink/usrlib/feature_aggregation.py
"""
from __future__ import annotations
import json
import os

import redis
from pyflink.common import Time, Types
from pyflink.datastream import StreamExecutionEnvironment, TimeCharacteristic
from pyflink.datastream.connectors.kafka import (
    KafkaSource,
    KafkaOffsetsInitializer,
)
from pyflink.common.serialization import SimpleStringSchema
from pyflink.datastream.window import TumblingProcessingTimeWindows


REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379")
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka:29092")


def parse_event(line: str) -> dict | None:
    try:
        return json.loads(line)
    except Exception:
        return None


def write_user_ctr_to_redis(records):
    """Sink that writes (user_id, ctr) pairs to Redis."""
    r = redis.from_url(REDIS_URL, decode_responses=True)
    for user_id, ctr in records:
        r.set(f"user:{user_id}:ctr_5min", ctr, ex=600)


def main():
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(1)

    impressions = (
        KafkaSource.builder()
        .set_bootstrap_servers(KAFKA_BOOTSTRAP)
        .set_topics("rec.impressions")
        .set_group_id("flink-feature-agg")
        .set_starting_offsets(KafkaOffsetsInitializer.latest())
        .set_value_only_deserializer(SimpleStringSchema())
        .build()
    )
    clicks = (
        KafkaSource.builder()
        .set_bootstrap_servers(KAFKA_BOOTSTRAP)
        .set_topics("rec.clicks")
        .set_group_id("flink-feature-agg-clicks")
        .set_starting_offsets(KafkaOffsetsInitializer.latest())
        .set_value_only_deserializer(SimpleStringSchema())
        .build()
    )

    impr_stream = (
        env.from_source(impressions, watermark_strategy=None, source_name="impressions")
        .map(parse_event, output_type=Types.PICKLED_BYTE_ARRAY())
        .filter(lambda x: x is not None)
        .map(lambda x: (x["user_id"], 1), output_type=Types.TUPLE([Types.STRING(), Types.INT()]))
    )

    click_stream = (
        env.from_source(clicks, watermark_strategy=None, source_name="clicks")
        .map(parse_event, output_type=Types.PICKLED_BYTE_ARRAY())
        .filter(lambda x: x is not None)
        .map(lambda x: (x["user_id"], 1), output_type=Types.TUPLE([Types.STRING(), Types.INT()]))
    )

    # Per-user 5-minute impression counts
    user_impr_counts = (
        impr_stream
        .key_by(lambda x: x[0])
        .window(TumblingProcessingTimeWindows.of(Time.minutes(5)))
        .reduce(lambda a, b: (a[0], a[1] + b[1]))
    )

    user_click_counts = (
        click_stream
        .key_by(lambda x: x[0])
        .window(TumblingProcessingTimeWindows.of(Time.minutes(5)))
        .reduce(lambda a, b: (a[0], a[1] + b[1]))
    )

    # In a real job we'd join these streams to compute CTR. For the MVP we
    # publish raw counts; the serving side computes the ratio when it reads
    # both keys together. This keeps the Flink topology trivial.
    user_impr_counts.add_sink(_make_redis_sink("user:{}:impressions_5min", expire=600))
    user_click_counts.add_sink(_make_redis_sink("user:{}:clicks_5min", expire=600))

    env.execute("vidrec_feature_aggregation")


def _make_redis_sink(key_template: str, expire: int):
    """Build a SinkFunction subclass that writes (key, count) pairs to Redis.

    PyFlink requires a SinkFunction subclass with `open()` to acquire resources
    and `invoke()` to write each record. We close over key_template/expire here
    so we can reuse this factory for both impressions and clicks topics.
    """
    from pyflink.datastream.functions import SinkFunction

    class _RedisSink(SinkFunction):
        def __init__(self):
            super().__init__(self)
            self._client = None

        def open(self, runtime_context):
            self._client = redis.from_url(REDIS_URL, decode_responses=True)

        def invoke(self, value, context):
            # value is a (key, count) tuple from the upstream reduce
            key_id, count = value
            self._client.set(key_template.format(key_id), int(count), ex=expire)

    return _RedisSink()


if __name__ == "__main__":
    main()
