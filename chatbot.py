import re
from datetime import date, datetime, timedelta
from typing import Literal
from uuid import uuid4

from pydantic import Field

from engine import (
    Engine,
    Model,
    Purchase,
    ServiceError,
    applicability,
    assess,
    norm,
    product_label,
    today,
)
from memory import PurchaseMemory


class DateValue(Model):
    field: Literal['purchase_date', 'receipt_date', 'return_date']
    absolute: date | None = None
    anchor: Literal['today', 'purchase_date', 'receipt_date', 'unknown'] = 'unknown'
    offset_days: int = Field(default=0, ge=-36500, le=36500)


class PurchaseChanges(Purchase):
    country: str | None = None


class Intent(Model):
    kind: Literal['purchase', 'general', 'hypothetical', 'compare', 'actual', 'recap', 'casual']
    details: PurchaseChanges = Field(default_factory=PurchaseChanges)
    clear_fields: list[str] = Field(default_factory=list, max_length=16)
    dates: list[DateValue] = Field(default_factory=list, max_length=3)
    same_conditions: bool = False
    new_purchase: bool = False
    retailers: list[str] = Field(default_factory=list, max_length=3)
    casual_reply: str = ''
    prior_purchase: int | None = Field(default=None, ge=0, le=3)


QUESTIONS = {
    'retailer': 'Which retailer did you buy it from?',
    'product': 'What product are you asking about?',
    'purchase_date': 'What date did you purchase the item?',
    'receipt_date': 'What date did you receive the item?',
    'return_date': 'What date are you planning to return it?',
    'channel': 'Was it purchased in-store or online?',
    'seller': 'Who sold it: the retailer directly or a marketplace seller?',
    'platform': 'Which shopping platform did you use?',
    'condition': 'Is it unused, gently used, used, or damaged?',
    'packaging': 'Is the item still unopened, or has the packaging been opened?',
    'proof': 'What proof of purchase can you provide?',
    'size_inches': 'What is the screen size in inches?',
    'country': 'In which country did you purchase it?',
}
INTENT_PROMPT = """Read the latest message using the purchase state and pending question.
Only put explicit changes in details. Leave unknown facts null. Do not infer receipt from purchase,
seller from retailer, or usage from opened packaging. When the user explicitly says bought
directly from the retailer, seller is that retailer. Normalize store/in-store to channel='in-store'. Keep condition and packaging separate.
Use condition='unused' for unused items. 'Original packaging' alone means packaging='original',
never 'unopened' unless explicitly confirmed. For direct online purchases set channel='online'.
Keep the retailer as the store name without a domain suffix.
Use a short category path, most specific type first, such as televisions, consumer electronics.
Set same_conditions=true when the user explicitly corrects the product type for the same transaction.
Use hypothetical for 'what if', compare for retailer comparisons, actual to return to the actual
purchase, general for policy information, casual for small talk, and purchase for other updates.
Use recap when asked to describe the original purchase or what the shopper bought.
A hypothetical change to a marketplace seller keeps the retailer and changes seller to
'third-party seller' unless a seller or program is named. Keep other facts unchanged.
If answering a seller question, put the seller or program in seller, not retailer.
A standalone question about a different product is a new_purchase: do not copy the previous retailer, dates or condition. A correction to the same transaction is not a new purchase.
A retailer correction is purchase, not hypothetical. Set new_purchase for a different transaction.
A brief reply can answer the pending field. Put ALL dates in dates, never in details. Use an absolute
date only with a clear year; otherwise use today/purchase_date/receipt_date and an integer day offset.
Use unknown anchor if ambiguous. Python will calculate dates. A policy's duration is not a proposed
return date. Set same_conditions only for explicit carryover; clear_fields lists retracted facts.
For comparisons, supply up to three retailer names. Reuse conditions when comparing the same item.
prior_purchase is the supplied index of an earlier actual purchase ONLY if the user clearly refers
to that transaction, including when comparing it to other retailers. Otherwise leave it null.
Never copy hypothetical facts into a real purchase or fill details from prior_purchases.
For a new transaction, leave prior_purchase null. A casual reply must contain no policy claims."""


def fresh_state():
    return {
        'actual': Purchase(),
        'hypothetical': None,
        'active': 'actual',
        'memory': PurchaseMemory(),
        'purchase_id': str(uuid4()),
        'pending': None,
        'history': [],
        'last_general': False,
        'date_problem': None,
    }


def make_reply(text, **details):
    reply = {'text': text, 'sources': [], 'notes': [], 'comparison': [], 'diagnostics': []}
    reply.update(details)
    return reply


def parse_date(text, reference):
    value = text.strip().rstrip('.!')
    offsets = {'today': 0, 'yesterday': -1, 'tomorrow': 1, 'a week ago': -7, 'next week': 7}
    if value.casefold() in offsets:
        return reference + timedelta(days=offsets[value.casefold()])
    value = re.sub('(?<=\\d)(st|nd|rd|th)\\b', '', value, flags=re.IGNORECASE)
    formats = ('%Y-%m-%d', '%B %d, %Y', '%b %d, %Y', '%B %d %Y', '%b %d %Y', '%d %B %Y', '%d %b %Y')
    for format_string in formats:
        try:
            return datetime.strptime(value, format_string).date()
        except ValueError:
            continue
    return None


def resolve_dates(values, dates, reference):
    pending = list(dates)
    if len({item.field for item in pending}) != len(pending):
        raise ValueError('duplicate_date_update')
    while pending:
        changed = False
        waiting_fields = {item.field for item in pending}
        for item in pending[:]:
            if item.absolute is not None:
                result = item.absolute
            elif item.anchor == 'today':
                result = reference + timedelta(days=item.offset_days)
            elif item.anchor in waiting_fields or not isinstance(values.get(item.anchor), date):
                continue
            else:
                result = values[item.anchor] + timedelta(days=item.offset_days)
            values[item.field] = result
            pending.remove(item)
            changed = True
        if not changed:
            for item in pending:
                values[item.field] = None
            return pending[0].field
    return None


def update_purchase(state, intent, reference):
    target = state['active']
    changes = intent.details.model_dump(exclude_unset=True, exclude_none=True)
    changes = {k: v for k, v in changes.items() if v != [] and not k.endswith('_date')}
    if intent.kind == 'actual':
        target = 'actual'
    elif intent.kind in {'hypothetical', 'compare', 'general'}:
        base = state[target]
        different = changes.get('retailer') and changes['retailer'] != base.retailer
        if intent.new_purchase:
            base = Purchase()
        elif different and not intent.same_conditions and intent.kind != 'compare':
            base = Purchase(
                product=base.product,
                category=base.category,
                size_inches=base.size_inches,
                country=base.country,
            )
        state['hypothetical'] = base.model_copy(deep=True)
        target = 'hypothetical'
    elif intent.new_purchase or (
        target == 'actual'
        and changes.get('category')
        and state[target].category
        and product_label(changes['category'][0]) != product_label(state[target].category[0])
        and not intent.same_conditions
    ):
        target = 'actual'
        state['purchase_id'] = str(uuid4())
        state['actual'] = Purchase()
        state['hypothetical'] = None
        state['last_general'] = False
        state['pending'] = None
    values = state[target].model_dump()
    if changes.get('retailer') and norm(changes['retailer']) != norm(values['retailer']):
        values.update(seller=None, platform=None)
    defaults = Purchase().model_dump()
    for field in intent.clear_fields:
        if field in defaults:
            values[field] = defaults[field]
    values.update(changes)
    state['date_problem'] = resolve_dates(values, intent.dates, reference)
    purchase = Purchase(**values)
    state[target] = purchase
    state['active'] = target
    return purchase


def purchase_summary(purchase):
    if not purchase.product and not purchase.retailer:
        return make_reply('I have no purchase recorded in this conversation yet.')
    facts = [
        ('Item', purchase.product), ('Retailer', purchase.retailer),
        ('Seller', purchase.seller), ('Channel', purchase.channel),
        ('Condition', purchase.condition), ('Packaging', purchase.packaging),
        ('Proof of purchase', purchase.proof),
    ]
    for label, value in [('Purchased', purchase.purchase_date), ('Received', purchase.receipt_date),
                         ('Planned return', purchase.return_date)]:
        if value:
            facts.append((label, f'{value:%B} {value.day}, {value.year}'))
    lines = [f'- **{label}** — {value}' for label, value in facts if value]
    return make_reply('**Your original purchase**\n\n' + '\n'.join(lines), retailer=purchase.retailer)


def format_reply(purchase, bundle, result):
    text = f'**{result.status}** — {result.reason}'
    if result.deadline:
        text += f' Calculated deadline: **{result.deadline:%B %d, %Y}**.'
    if result.missing:
        if result.missing == 'seller' and purchase.seller and norm(purchase.seller) != norm(purchase.retailer):
            text += '\n\nWhich seller or partner program is listed on the order?'
        else:
            text += '\n\n' + QUESTIONS.get(result.missing, f'Please clarify {result.missing}.')
    pages = {page.id: page for page in bundle.pages}
    rules = [rule for rule in bundle.policy.rules if rule.id in result.rule_ids]
    if not rules and result.missing != 'seller':
        rules = [r for r in bundle.policy.rules if applicability(r, purchase) == 'matched'][:4]
    sources = []
    for rule in rules:
        if rule.source not in pages:
            continue
        source = {'url': pages[rule.source].url, 'quote': rule.quote}
        if source not in sources:
            sources.append(source)
    return make_reply(
        text,
        sources=sources,
        notes=result.notes,
        diagnostics=bundle.diagnostics,
        retailer=purchase.retailer,
        status=result.status,
        deadline=str(result.deadline or ''),
    )


def evaluate_purchase(state, engine, purchase, reference, refresh=False, general=False):
    if not purchase.retailer or (not purchase.product and (not general)):
        field = 'retailer' if not purchase.retailer else 'product'
        state['pending'] = field
        return make_reply(QUESTIONS[field])
    bundle = engine.research(purchase, refresh=refresh)
    result = assess(purchase, bundle, on=reference, general=general)
    state['last_general'] = general
    state['pending'] = result.missing
    return format_reply(purchase, bundle, result)


def compare_retailers(state, engine, purchase, retailers, reference):
    reply = make_reply(
        "Here is the comparison using the stated facts. Each retailer's conditions still apply."
    )
    general = not (purchase.purchase_date or purchase.receipt_date)
    for retailer in retailers:
        scenario = purchase.model_copy(update={'retailer': retailer})
        if norm(retailer) != norm(purchase.retailer):
            scenario.seller = scenario.platform = None
        part = evaluate_purchase(state, engine, scenario, reference, general=general)
        reply['comparison'].append(
            {
                'Retailer': retailer,
                'Assessment': part.get('status', 'Needs information'),
                'Details': part['text'],
                'Deadline': part.get('deadline', ''),
            }
        )
        for field in ('sources', 'notes', 'diagnostics'):
            reply[field].extend(part[field])
    reply['notes'] = list(dict.fromkeys(reply['notes']))
    return reply


def local_intent(message, state, reference):
    """Only bypass Gemini when the requested edit is unambiguous."""
    text = norm(message)
    if text in {'hello', 'hi', 'hey'}:
        return Intent(kind='casual', casual_reply='Hi! What did you buy, and from which retailer?')
    if text in {
        'ok',
        'okay',
        'thanks',
        'thank you',
        'okay thanks',
        'ok thanks',
        'thanks a lot',
        'thank you very much',
    }:
        return Intent(kind='casual', casual_reply="You're welcome!")
    if text in {'back to my actual purchase', 'back to my original purchase', 'my actual purchase'}:
        return Intent(kind='actual')
    if re.fullmatch(
        r'what (?:was|is) my (?:original|actual) purchase|what did i (?:originally )?(?:buy|purchase)'
        r'|(?:show|remind) me (?:of )?my (?:original|actual) purchase', text
    ):
        return Intent(kind='recap')
    if state[state['active']].product:
        if re.fullmatch(
            r'what if (?:i (?:bought|purchased) (?:it|this) from|it (?:was|is) sold by) '
            r'(?:a |an )?(?:third party(?: seller)?|marketplace seller)(?: instead)?', text
        ):
            return Intent(kind='hypothetical', details=PurchaseChanges(seller='third-party seller'))
        if re.fullmatch(
            r'what if i opened (?:the |its )?(?:packaging|box|package) '
            r'but (?:i )?(?:never used|didn t use|did not use) it', text
        ):
            return Intent(kind='hypothetical', details=PurchaseChanges(packaging='opened', condition='unused'))
    pending = state['pending']
    if pending in {'purchase_date', 'receipt_date', 'return_date'}:
        date_text = message.strip()
        if pending == 'purchase_date':
            date_text = re.sub(
                r'^(?:i\s+)?(?:bought|brought|purchased)\s+(?:(?:it|this|the item)\s+)?(?:on\s+)?',
                '', date_text, flags=re.IGNORECASE,
            )
        parsed = parse_date(date_text, reference)
        if parsed:
            return Intent(kind='purchase', dates=[DateValue(field=pending, absolute=parsed)])
    options = {
        'condition': {'unused', 'gently used', 'used', 'damaged'},
        'packaging': {'factory sealed', 'sealed', 'opened', 'unopened', 'missing'},
        'channel': {'online', 'in store'},
        'proof': {'receipt', 'original receipt', 'proof of purchase'},
    }
    if pending == 'packaging' and text in {
        'still unopened',
        'it is unopened',
        'it s unopened',
        'yes unopened',
    }:
        text = 'unopened'
    if text in options.get(pending, set()):
        return Intent(kind='purchase', details=PurchaseChanges(**{pending: text}))
    match = re.fullmatch(
        r'what if i return (?:it|this) (?:on )?(.+?)\??', message.strip(), re.IGNORECASE
    )
    if match and state[state['active']].product:
        parsed = parse_date(match[1], reference)
        if parsed:
            return Intent(kind='hypothetical', dates=[DateValue(field='return_date', absolute=parsed)])


def preserve_explicit_facts(message, details):
    """Keep explicit statements about the purchase even if the intent parser omitted them."""
    text = norm(message)
    if re.search(r'\b(?:bought|purchased) (?:an? |the )?unused\b', text):
        details.condition = 'unused'
    if 'original packaging' in text and not re.search(
        r'\b(?:open|opened|unopened|sealed|missing)\b', text
    ):
        details.packaging = 'original'
    if details.retailer:
        name = norm(details.retailer).removesuffix(' com')
        if f'directly from {name} online' in text:
            details.retailer = re.sub(r'\.com$', '', details.retailer, flags=re.IGNORECASE)
            details.seller = details.retailer
            details.channel = 'online'


def answer_message(message, state, engine, reference):
    intent = local_intent(message, state, reference)
    if intent is None:
        prior = [
            (key, item) for key, item in state['memory'].recall(message) if key != state['purchase_id']
        ]
        hypothetical = state['hypothetical']
        data = {
            'message': message,
            'today': str(reference),
            'active': state['active'],
            'pending': state['pending'],
            'actual': state['actual'].model_dump(mode='json'),
            'hypothetical': hypothetical.model_dump(mode='json') if hypothetical else None,
            'prior_purchases': [{'index': i, 'purchase': item} for i, (_, item) in enumerate(prior)],
            'history': [{'role': h['role'], 'text': h['text']} for h in state['history'][-6:]],
        }
        intent = engine.llm.ask(INTENT_PROMPT, data, Intent)
        if intent.kind == 'purchase':
            preserve_explicit_facts(message, intent.details)
        if intent.prior_purchase is not None and not intent.new_purchase and intent.kind != 'casual':
            if intent.prior_purchase >= len(prior):
                return make_reply(
                    'Which earlier purchase do you mean? Please name the item and retailer.'
                )
            key, item = prior[intent.prior_purchase]
            state['actual'] = Purchase.model_validate(item)
            state['purchase_id'] = key
            state['active'] = 'actual'
            state['hypothetical'] = None
            state['pending'] = None
    if intent.kind == 'casual':
        return make_reply(intent.casual_reply or "You're welcome.")
    if intent.kind == 'recap':
        if state['active'] != 'actual':
            state.update(active='actual', pending=None, date_problem=None, last_general=False)
        return purchase_summary(state['actual'])
    if intent.kind == 'compare':
        # Each comparison is a preview. Keep the active purchase and pending question intact.
        preview = state.copy()
        purchase = update_purchase(preview, intent, reference)
        if preview['date_problem']:
            return make_reply('Please include the full dates in your comparison request.')
        if not intent.retailers:
            return make_reply('Which retailers would you like to compare?')
        return compare_retailers(preview, engine, purchase, intent.retailers, reference)
    previous = state['actual']
    previous_id = state['purchase_id']
    purchase = update_purchase(state, intent, reference)
    if state['active'] == 'actual' and (purchase != previous or previous_id != state['purchase_id']):
        state['memory'].save(state['purchase_id'], purchase)
    if state['date_problem']:
        field = state['date_problem']
        state['pending'] = field
        return make_reply('I need a clear starting event or date. ' + QUESTIONS[field])
    return evaluate_purchase(state, engine, purchase, reference, general=intent.kind == 'general')


def handle(message, state, engine: Engine, on=None):
    try:
        reply = answer_message(message, state, engine, on or today())
    except (ServiceError, ValueError, OverflowError) as error:
        category = str(error) if isinstance(error, ServiceError) else 'invalid_structured_output'
        reply = make_reply(
            "I couldn't reliably interpret or research that request. Please retry; no return eligibility has been confirmed.",
            diagnostics=[{'category': category}],
        )
    state['history'].extend([{'role': 'user', 'text': message}, {'role': 'assistant', **reply}])
    state['history'] = state['history'][-60:]
    return reply


def refresh_policy(state, engine: Engine, on=None):
    purchase = state[state['active']]
    reply = evaluate_purchase(
        state, engine, purchase, on or today(), refresh=True, general=state['last_general']
    )
    state['history'].append({'role': 'assistant', **reply})
    state['history'] = state['history'][-60:]
    return reply
