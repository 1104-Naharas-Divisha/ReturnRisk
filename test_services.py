"""Optional integration tests. Point TEST_*_URL at disposable local services."""

import os
from datetime import date
from unittest.mock import Mock, patch
from uuid import uuid4

import psycopg
import pytest
import redis
from streamlit.testing.v1 import AppTest

from chatbot import DateValue, Intent, PurchaseChanges, fresh_state, handle
from engine import Engine, Purchase
from test_research import ORDER, TODAY, checked, window


@pytest.fixture
def services(monkeypatch):
    for name in ('DATABASE_URL', 'REDIS_URL'):
        monkeypatch.delenv(name, raising=False)

    def enable(name):
        url = os.getenv('TEST_' + name)
        if not url:
            pytest.skip(f'Set TEST_{name} to enable this test')
        monkeypatch.setenv(name, url)
        return url

    return enable


def test_memory_recall_comparison_and_isolation(services):
    url = services('DATABASE_URL')
    state = fresh_state()
    engine = Mock()
    engine.research.return_value = checked(window())
    engine.llm.ask.side_effect = [
        Intent(
            kind='purchase',
            details=PurchaseChanges(retailer='Shop', product='lamp', seller='Acme'),
            dates=[DateValue(field='receipt_date', absolute=date(2026, 10, 1))],
        ),
        Intent(
            kind='purchase',
            new_purchase=True,
            details=PurchaseChanges(product='toaster', retailer='Store'),
        ),
        Intent(kind='compare', prior_purchase=0, retailers=['Shop', 'Other']),
    ]
    handle('My lamp from Shop, sold by Acme, arrived October 1, 2026', state, engine, TODAY)
    handle('I also bought a toaster at Store', state, engine, TODAY)
    reply = handle('Compare my lamp at Shop and Other', state, engine, TODAY)
    assert len(reply['comparison']) == 2
    assert engine.llm.ask.call_args.args[1]['prior_purchases'][0]['purchase']['product'] == 'lamp'
    assert state['actual'].seller == 'Acme'
    assert state['hypothetical'].seller is None
    assert state['hypothetical'].receipt_date == date(2026, 10, 1)
    handle('What if I return it on November 10, 2026?', state, engine, TODAY)
    assert state['actual'].return_date is None
    memory = state['memory']
    matches = memory.recall('lamp')
    assert len(matches) == 2 and matches[0][1]['product'] == 'lamp'
    assert all(item['return_date'] is None for _, item in matches)
    memory.save(state['purchase_id'], state['actual'].model_copy(update={'condition': 'used'}))
    assert len(memory.recall('lamp')) == 2
    assert memory.recall('lamp')[0][1]['condition'] == 'used'
    other = fresh_state()['memory']
    other.save(str(uuid4()), Purchase(retailer='Other', product='mug'))
    assert [item['product'] for _, item in other.recall('lamp')] == ['mug']
    with psycopg.connect(url) as conn:
        count = conn.execute(
            'SELECT count(*) FROM store_vectors WHERE prefix = %s', ('.'.join(memory.namespace),)
        ).fetchone()[0]
        assert count == 2


def test_redis_shared_cache_ttl_and_refresh(services, monkeypatch):
    client = redis.Redis.from_url(services('REDIS_URL'))
    assert client.config_get('maxmemory-policy')['maxmemory-policy'] == 'allkeys-lfu'
    assert int(client.config_get('maxmemory')['maxmemory']) > 0
    monkeypatch.setenv('POLICY_TTL_SECONDS', '60')
    model = uuid4().hex
    engine = Engine(llm=Mock(model=model))
    with (
        patch.object(engine, 'official_domain', return_value='example.com'),
        patch.object(engine, 'find_policy_pages', return_value=checked(window()).pages),
        patch.object(engine, '_interpret', return_value=checked(window())) as interpret,
        patch.object(engine.policies, 'put', wraps=engine.policies.put) as put,
    ):
        engine.research(ORDER)
        key, data = put.call_args.args
        assert 0 < client.ttl(key) <= 60
        assert 'receipt_date":' not in data and '2026-10-01' not in data
        other = Engine(llm=Mock(model=model))
        hit = other.research(ORDER.model_copy(update={'return_date': TODAY}))
        assert hit.diagnostics == [{'category': 'policy_cache_hit'}]
        other.llm.ask.assert_not_called()
        engine.research(ORDER.model_copy(update={'seller': 'Acme'}))
        engine.research(ORDER, refresh=True)
        assert interpret.call_count == 3
        client.expire(key, 0)
        engine.research(ORDER)
        assert interpret.call_count == 4


def test_unavailable_services_leave_session_usable(services, monkeypatch):
    monkeypatch.setenv('REDIS_URL', 'redis://127.0.0.1:1/0')
    monkeypatch.setenv('DATABASE_URL', 'postgresql://127.0.0.1:1/test?connect_timeout=1')
    memory = fresh_state()['memory']
    memory.save(str(uuid4()), ORDER)
    assert memory.recall('test') == []
    cache = Engine().policies
    cache.put('test', 'session')
    assert cache.get('test') == 'session'


def test_streamlit_chat_and_reset(services):
    app = AppTest.from_file('app.py', default_timeout=15).run()
    app.chat_input[0].set_value('Thank you').run()
    assert not app.exception and len(app.chat_message) == 2
    app.button[0].click().run()
    assert not app.exception and not app.chat_message
