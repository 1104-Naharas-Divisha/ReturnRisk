"""Replay the same shopping conversations against either project version."""

from argparse import ArgumentParser
from statistics import median
from time import perf_counter

from chatbot import fresh_state, handle
from engine import Engine

MESSAGES = (
    (
        'I bought an unused lamp directly from Target online in the US on October 1, 2026. '
        'It arrived October 5, 2026. I have my receipt and original packaging. '
        'Can I return it on October 20, 2026?'
    ),
    'What if I return it on November 10, 2026?',
    'Back to my actual purchase',
)


def benchmark(runs):
    timings = [[] for _ in MESSAGES]
    for run in range(runs):
        engine, state = Engine(), fresh_state()
        for step, message in enumerate(MESSAGES):
            start = perf_counter()
            reply = handle(message, state, engine)
            elapsed = perf_counter() - start
            status = reply.get('status', 'No assessment')
            hit = any(e.get('category') == 'policy_cache_hit' for e in reply['diagnostics'])
            print(f'Run {run + 1}, turn {step + 1}, {elapsed:.3f}s, {status}, cache_hit={hit}')
            if status in {'Conditionally eligible', 'Outside stated window', 'Appears ineligible'}:
                timings[step].append(elapsed)
    for step, samples in enumerate(timings, 1):
        p50 = f'{median(samples):.3f}s' if samples else 'unavailable'
        print(f'Turn {step} | {len(samples)}/{runs} decisions | p50 {p50}')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=3)
    benchmark(parser.parse_args().runs)
