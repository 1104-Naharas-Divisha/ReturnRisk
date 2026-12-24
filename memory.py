"""Store one updatable record per real purchase, scoped to a conversation."""

import json
import logging
import os
import re
from contextlib import contextmanager
from hashlib import blake2s
from uuid import uuid4

from psycopg import Error

LOG = logging.getLogger('returnrisk')
DIMS = 512


def vectors(texts):
    """Hash product and retailer terms locally so recall needs no embedding API."""
    result = []
    for text in texts:
        vector = [0.0] * DIMS
        for word in re.findall(r'\w+', text.casefold()):
            digest = blake2s(word.encode(), digest_size=4).digest()
            vector[int.from_bytes(digest, 'big') % DIMS] += 1
        result.append(vector)
    return result


class PurchaseMemory:
    def __init__(self):
        self.url = os.getenv('DATABASE_URL')
        self.namespace = ('returnrisk', uuid4().hex, 'actual')
        self.ready = False

    @contextmanager
    def connect(self):
        from langgraph.store.postgres import PostgresStore

        index = {'dims': DIMS, 'embed': vectors, 'fields': ['content.label']}
        with PostgresStore.from_conn_string(self.url, index=index) as store:
            if not self.ready:
                store.setup()
                self.ready = True
            yield store

    def save(self, key, purchase):
        if not self.url or not purchase.product or not purchase.retailer:
            return
        from langmem import create_manage_memory_tool

        label = ' '.join(
            filter(None, [purchase.product, *purchase.category, purchase.retailer, purchase.seller])
        )
        content = {'label': label, 'purchase': purchase.model_dump(mode='json')}
        try:
            with self.connect() as store:
                manage = create_manage_memory_tool(self.namespace, store=store, schema=dict)
                manage.invoke({'action': 'update', 'id': key, 'content': content})
        except (Error, ValueError, OSError) as exc:
            LOG.warning('Purchase memory write failed (%s)', type(exc).__name__)

    def recall(self, message):
        if not self.url or not self.ready:
            return []
        from langmem import create_search_memory_tool

        try:
            with self.connect() as store:
                search = create_search_memory_tool(self.namespace, store=store)
                rows = json.loads(search.invoke({'query': message, 'limit': 4}))
                return [(row['key'], row['value']['content']['purchase']) for row in rows]
        except (Error, ValueError, OSError) as exc:
            LOG.warning('Purchase memory lookup failed (%s)', type(exc).__name__)
            return []
