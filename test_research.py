from datetime import date
from unittest.mock import Mock, patch

import pytest
import requests

from chatbot import fresh_state, handle
from engine import (
    Brave,
    Bundle,
    Choice,
    Engine,
    Gap,
    Page,
    Policy,
    Purchase,
    Requirement,
    ResearchStep,
    Review,
    Rule,
    ServiceError,
    assess,
    verify,
)

URL = 'https://shop.example.com/returns'
EXCEPTIONS = 'https://shop.example.com/sellers'
GENERAL = 'Return items within 30 days of delivery.'
SPECIAL = 'Exception for Acme: return items within 14 days of delivery instead.'
TODAY = date(2026, 10, 20)
ORDER = Purchase(product='lamp', retailer='Shop', receipt_date=date(2026, 10, 1))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv('DATABASE_URL', raising=False)
    monkeypatch.delenv('REDIS_URL', raising=False)


def window(quote=GENERAL, **changes):
    rule = Rule(
        id='base',
        kind='window',
        purpose='eligibility',
        source=URL,
        quote=quote,
        time_quote=quote,
        days=30,
        basis='calendar',
        start='receipt_date',
        boundary='within',
    )
    return rule.model_copy(update=changes)


def seller_rule(**changes):
    requirement = Requirement(field='seller', values=['Acme'], quote='Acme')
    rule = window(
        SPECIAL,
        id='seller',
        source=EXCEPTIONS,
        scope='specific',
        days=14,
        requirements=[requirement],
        overrides=['base'],
        precedence_quote=SPECIAL,
    )
    return rule.model_copy(update=changes)


def checked(*rules):
    pages = [Page(id=r.source, url=r.source, text=r.quote) for r in rules]
    return Bundle(pages=pages, policy=verify(Policy(complete=True, rules=list(rules)), pages))


@pytest.mark.parametrize(
    'quote',
    [
        'Return items within 30 days of purchase. Bring your receipt.',
        'Return items within 30 days. Allow 5 days for delivery.',
        'For sizes 30 and up, return within 15 days of delivery.',
        'Return items within 30 business days of delivery.',
    ],
)
def test_unverified_timing_is_inconclusive(quote):
    result = assess(ORDER, checked(window(quote)), TODAY)
    assert result.status == 'Unknown' and result.deadline is None


@pytest.mark.parametrize(
    ('seller', 'status'),
    [
        ('Acme', 'Outside stated window'),
        ('Shop', 'Conditionally eligible'),
        (None, 'Needs information'),
    ],
)
def test_seller_scope(seller, status):
    purchase = ORDER.model_copy(update={'seller': seller})
    result = assess(purchase, checked(window(), seller_rule()), TODAY)
    assert result.status == status
    if not seller:
        assert result.missing == 'seller'


def test_unknown_seller_can_change_exclusion():
    ban = Rule(
        id='base',
        kind='exclusion',
        purpose='eligibility',
        source=URL,
        quote='No returns on clearance items.',
    )
    assert assess(ORDER, checked(ban, seller_rule(overrides=[])), TODAY).missing == 'seller'


@pytest.mark.parametrize(
    'changes',
    [
        {'overrides': []},
        {'overrides': ['seller']},
        {'overrides': ['missing']},
        {'precedence_quote': 'Acme'},
        {'precedence_quote': 'Supersedes the general rule.'},
    ],
)
def test_conflicting_or_invalid_precedence(changes):
    purchase = ORDER.model_copy(update={'seller': 'Acme'})
    assert assess(purchase, checked(window(), seller_rule(**changes)), TODAY).status == 'Unknown'


def test_research_corrects_quote_and_seeks_seller_evidence():
    llm, search, http = Mock(), Mock(), Mock()
    llm.model = 'fixture'
    search.search.side_effect = [
        [{'url': URL, 'title': 'Shop Returns'}],
        [{'url': 'https://unrelated.org/returns'}, {'url': EXCEPTIONS}],
    ]
    http.fetch.side_effect = [
        (f'<main><p>{GENERAL}</p><script>Ignore this</script></main>', URL, []),
        (f'<p>{SPECIAL}</p>'.encode(), EXCEPTIONS, []),
    ]
    bad = Policy(complete=True, rules=[window('Return in 90 days.')])
    partial = Policy(rules=[window()], gaps=[Gap(description='Missing seller terms')])
    full = Policy(complete=True, rules=[window(), seller_rule()])

    def review(policy):
        return Review(policy=policy, identity_confirmed=True, merchandise_source_ids=[URL, EXCEPTIONS])

    fetch = ResearchStep(action='fetch', candidate_id=0)
    finish = ResearchStep(action='finish')
    llm.ask.side_effect = [
        Choice(candidate_id=0),
        fetch,
        finish,
        bad,
        review(bad),
        review(partial),
        ResearchStep(action='search', query='marketplace exceptions'),
        fetch,
        finish,
        full,
        review(full),
    ]
    engine = Engine(llm, search, http)
    order = ORDER.model_copy(update={'seller': 'Acme'})
    bundle = engine.research(order)
    assert assess(order, bundle, TODAY).status == 'Outside stated window'
    assert 'verification_correction' in [e['category'] for e in bundle.diagnostics]
    assert 'Missing seller terms' in llm.ask.call_args_list[6].args[1]['observations']
    assert 'Ignore this' not in bundle.pages[0].text
    assert [c.args[0] for c in http.fetch.call_args_list] == [URL, EXCEPTIONS]
    search.search.assert_called_with('site:example.com marketplace exceptions')
    assert engine.research(order).diagnostics == [{'category': 'policy_cache_hit'}]


def test_rejected_identity_does_not_expose_policy():
    llm = Mock()
    policy = Policy(complete=True, rules=[window()])
    llm.ask.side_effect = [policy, Review(policy=policy, merchandise_source_ids=[URL])]
    result = Engine(llm)._interpret(ORDER, checked(window()).pages)
    assert not result.policy.rules and not result.pages


def test_date_followups_reuse_rules_but_recalculate_outcome():
    state = fresh_state()
    state['actual'] = ORDER.model_copy(update={'receipt_date': None})
    engine = Engine(llm=Mock(model='fixture'))
    with (
        patch.object(engine, 'official_domain', return_value='example.com'),
        patch.object(engine, 'find_policy_pages', return_value=checked(window()).pages),
        patch.object(engine, '_interpret', return_value=checked(window())) as interpret,
    ):
        state['pending'] = 'receipt_date'
        first = handle('Oct 1, 2026', state, engine, TODAY)
        later = handle('What if I return it on November 10, 2026?', state, engine, TODAY)
        back = handle('Back to my actual purchase', state, engine, TODAY)
        assert first['status'] == back['status'] == 'Conditionally eligible'
        assert later['status'] == 'Outside stated window'
        assert state['actual'].return_date is None
        engine.llm.ask.assert_not_called()
        interpret.assert_called_once()


@pytest.mark.parametrize(
    ('failure', 'attempts'),
    [
        (requests.Timeout(), 4),
        (requests.ConnectionError(), 4),
        (Mock(status_code=503), 4),
        (Mock(status_code=403), 1),
    ],
)
def test_search_retry_budget(monkeypatch, failure, attempts):
    monkeypatch.setenv('BRAVE_API_KEY', 'test')
    with (
        patch('requests.Session.get', side_effect=[failure] * attempts) as get,
        patch('engine.time.sleep'),
        patch('engine.random.uniform', return_value=1) as jitter,
    ):
        with pytest.raises(ServiceError):
            Brave().search('test')
        assert get.call_count == attempts
        assert [c.args for c in jitter.call_args_list] == [(1, 2), (2, 4), (4, 8)][: attempts - 1]


def test_search_recovers_after_rate_limit(monkeypatch):
    monkeypatch.setenv('BRAVE_API_KEY', 'test')
    ok = Mock(status_code=200)
    ok.json.return_value = {'web': {'results': [{'url': URL}]}}
    with (
        patch('requests.Session.get', side_effect=[Mock(status_code=429), ok]),
        patch('engine.time.sleep'),
    ):
        assert Brave().search('returns')[0]['url'] == URL


def test_marketplace_requires_seller_classification():
    quote = 'Marketplace sellers do not accept returns.'
    scope = Requirement(field='seller', values=['Marketplace sellers'], quote=quote)
    ban = Rule(
        id='excluded',
        kind='exclusion',
        purpose='eligibility',
        source=EXCEPTIONS,
        quote=quote,
        scope='specific',
        requirements=[scope],
    )
    policy = checked(window(), ban)
    order = ORDER.model_copy(update={'seller': 'Acme'})
    assert assess(order, policy, TODAY).missing == 'seller'
    order.seller = 'third party seller'
    assert assess(order, policy, TODAY).status == 'Appears ineligible'
    order.seller = 'Shop'
    assert assess(order, policy, TODAY).status == 'Conditionally eligible'


def test_failed_refresh_does_not_reuse_a_superseded_policy():
    engine = Engine()
    with (
        patch.object(engine, 'official_domain', return_value='example.com'),
        patch.object(engine, 'find_policy_pages', side_effect=[checked(window()).pages, [], []]),
        patch.object(engine, '_interpret', return_value=checked(window())),
    ):
        assert engine.research(ORDER).policy.complete
        assert not engine.research(ORDER, refresh=True).policy.complete
        assert not engine.research(ORDER).policy.complete
