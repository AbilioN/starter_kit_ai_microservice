"""Covers the worker's liveness beacon.

The point of the heartbeat is that a dead worker and an idle one are otherwise
indistinguishable from outside this process: both leave `openai_requests`
sitting still. Laravel's readiness probe reads this key
(CheckSystemHealthUseCase::checkAiBus), so its shape is a contract between the
two repos, not an internal detail.
"""

import json
import threading
import time
from datetime import datetime

import pytest

from ai_worker import worker
from ai_worker.config import Settings


class RecordingRedisClient:
    def __init__(self, fail_times: int = 0):
        self.beats: list[dict] = []
        self._lock = threading.Lock()
        self._fail_times = fail_times

    def write_heartbeat(self, payload: dict) -> None:
        with self._lock:
            if self._fail_times > 0:
                self._fail_times -= 1
                raise ConnectionError("redis is down")
            self.beats.append(payload)


@pytest.fixture(autouse=True)
def _reset_shutdown():
    worker._shutdown.clear()
    yield
    worker._shutdown.set()


@pytest.fixture
def settings() -> Settings:
    return Settings(openai_api_key="sk-test", worker_concurrency=4, heartbeat_interval_seconds=1)


def _beat_once(redis_client, settings, timeout: float = 5.0) -> None:
    thread = threading.Thread(
        target=worker._heartbeat_loop, args=(settings, redis_client), daemon=True
    )
    thread.start()

    deadline = time.time() + timeout
    while time.time() < deadline and not redis_client.beats:
        time.sleep(0.02)

    worker._shutdown.set()
    thread.join(timeout=2.0)


def test_heartbeat_reports_a_parseable_timestamp(settings):
    redis_client = RecordingRedisClient()

    _beat_once(redis_client, settings)

    assert redis_client.beats, "no heartbeat was written"
    beat = redis_client.beats[0]

    # Laravel parses this field; an unparseable value reads as "no heartbeat"
    # there, which would report a healthy worker as dead.
    assert datetime.fromisoformat(beat["at"]).tzinfo is not None
    assert json.dumps(beat)


def test_heartbeat_reports_the_configured_concurrency(settings):
    redis_client = RecordingRedisClient()

    _beat_once(redis_client, settings)

    assert redis_client.beats[0]["concurrency"] == 4
    assert redis_client.beats[0]["pid"] > 0


def test_a_redis_failure_does_not_kill_the_beacon(settings):
    # A blip must not silently stop the heartbeat for the life of the process:
    # the key's TTL would lapse and a perfectly healthy worker would be
    # reported as dead from then on.
    redis_client = RecordingRedisClient(fail_times=1)

    _beat_once(redis_client, settings)

    assert redis_client.beats, "beacon stopped after one Redis error"


def test_the_beacon_stops_on_shutdown(settings):
    redis_client = RecordingRedisClient()

    thread = threading.Thread(
        target=worker._heartbeat_loop, args=(settings, redis_client), daemon=True
    )
    thread.start()

    worker._shutdown.set()
    thread.join(timeout=3.0)

    assert not thread.is_alive()
