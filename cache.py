"""Share verified policy evidence, never a shopper's eligibility decision."""

import logging
import os
import time
from hashlib import sha256

from redis import Redis, RedisError
from redis.backoff import NoBackoff
from redis.retry import Retry

LOG = logging.getLogger('returnrisk')


class TTLCache:
    """A bounded dictionary with expiry times. Each session has its own caches."""

    def __init__(self, limit=64, clock=time.monotonic):
        self.data = {}
        self.limit = limit
        self.clock = clock

    def get(self, key):
        entry = self.data.pop(key, None)
        if entry is None:
            return None
        expires, value = entry
        if expires <= self.clock():
            return None
        self.data[key] = entry
        return value

    def put(self, key, value, ttl):
        self.data.pop(key, None)
        self.data[key] = (self.clock() + ttl, value)
        while len(self.data) > self.limit:
            del self.data[next(iter(self.data))]


class PolicyCache:
    def __init__(self):
        self.local = TTLCache()
        self.ttl = int(os.getenv('POLICY_TTL_SECONDS', '1200'))
        url = os.getenv('REDIS_URL')
        self.redis = (
            Redis.from_url(
                url,
                socket_timeout=1,
                socket_connect_timeout=1,
                retry=Retry(NoBackoff(), 0),
            )
            if url
            else None
        )

    @staticmethod
    def key(context):
        return 'returnrisk:policy:' + sha256(context.encode()).hexdigest()

    def get(self, key):
        if self.redis is not None:
            try:
                return self.redis.get(key)
            except RedisError:
                LOG.warning('Redis unavailable, using the session cache')
        return self.local.get(key)

    def invalidate(self, key):
        self.local.data.pop(key, None)
        if self.redis is not None:
            try:
                self.redis.delete(key)
            except RedisError:
                LOG.warning('Could not invalidate the Redis policy')

    def put(self, key, data):
        if self.redis is not None:
            try:
                self.redis.set(key, data, ex=self.ttl)
                return
            except RedisError:
                LOG.warning('Could not save the policy in Redis')
        self.local.put(key, data, self.ttl)
