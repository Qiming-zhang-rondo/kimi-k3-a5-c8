"""EP8 M=2 controls. Vary peer placement independently of expert counts."""
import random

from compare_decode import ROUTE_CONTROLS


def controlled_routes(rank, seed, pattern):
    """Return two Top-12 rows. Each destination gets 24 rows total.

    Slot j is assigned to exactly one source for each destination. Routing
    changes which token goes to an expert, but preserves its global count.
    12-active controls reuse the same experts for both tokens.
    """
    if rank not in range(8) or pattern not in ROUTE_CONTROLS:
        raise ValueError('Expected EP8 rank and M=2 placement control')
    active = int(pattern[-2:])
    # Every destination uses the same seeded permutation of local expert IDs.
    ids = random.Random(seed).sample(range(64), 24)
    rows = [[], []]
    for j in range(24):
        delta = j % 8 if pattern.startswith('spread') else int(pattern.startswith('ring'))
        dest = (rank + delta) % 8
        rows[j // 12].append(64 * dest + ids[j % active])
    return rows
