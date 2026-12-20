"""`cosmic-ray init` for mutation orders with too many combinations to enumerate (F45).

For an order k > 1 with a `mutation-limit`, the cosmic-ray fork reservoir-samples `limit` of
the k-combinations of all mutations whose locations are distinct. That draws a uniform sample
without replacement, but it walks through every combination. Tracr-Injection's int_sum has
524 mutations, so order 5 has 3.2e11 combinations, more than 100 hours of enumeration.

This script draws the same distribution by rejection: k distinct mutations uniformly at
random, redrawn if two share a location or the combination was already drawn. It writes the
session as `cosmic-ray init` does (same work-item format), so `cosmic-ray exec` runs it
unchanged. Run it in the working copy, like `cosmic-ray init`:

    python raspbugs/sample_init.py <config.toml> <session.sqlite> --seed <s>
"""

from __future__ import annotations

import random
import uuid
from math import comb
from pathlib import Path

import click

#: Orders with more combinations than this use `sample_combinations`; the fork's enumeration
#: handles fewer in at most a few hours (int_sum order 4: 3.1e9).
MAX_ENUMERATED = 10**10


def sample_combinations(locations: list, order: int, limit: int, rng: random.Random) -> list[tuple[int, ...]]:
    """`limit` distinct sorted index tuples of `order` items with pairwise distinct
    `locations`, uniformly without replacement (as the fork's reservoir sampling)."""
    seen, out = set(), []
    while len(out) < limit:
        idx = tuple(sorted(rng.sample(range(len(locations)), order)))
        if idx not in seen and len({locations[i] for i in idx}) == order:
            seen.add(idx)
            out.append(idx)
    return out


def n_combinations(module_path: str, order: int) -> int:
    from cosmic_ray.commands.init import _generate_mutations

    return comb(len(list(_generate_mutations([Path(module_path)], {}))), order)


@click.command()
@click.argument("config_file")
@click.argument("session_file")
@click.option("--seed", required=True, help="Seed of the sample (e.g. '<program>:<order>')")
def main(config_file, session_file, seed):
    import cosmic_ray.modules
    from cosmic_ray.commands.init import _generate_mutations
    from cosmic_ray.config import load_config
    from cosmic_ray.work_db import use_db
    from cosmic_ray.work_item import WorkItem

    cfg = load_config(config_file)
    order, limit = cfg["specific-order"], cfg["mutation-limit"]
    assert cfg["mutation-order"] == order > 1 and cfg["disable-overlapping-mutations"], cfg
    modules = cosmic_ray.modules.find_modules([Path(cfg["module-path"])])
    modules = cosmic_ray.modules.filter_paths(modules, cfg.get("excluded-modules", ()))
    mutations = list(_generate_mutations(modules, cfg.operators_config))
    locations = [(m.module_path, m.start_pos, m.end_pos) for m in mutations]
    combos = sample_combinations(locations, order, limit, random.Random(seed))
    with use_db(session_file) as db:
        db.clear()
        db.add_work_items(WorkItem(job_id=uuid.uuid4().hex, mutations=tuple(mutations[i] for i in idx))
                          for idx in combos)
    print(f"sampled {len(combos)} order-{order} mutants of {len(mutations)} mutations "
          f"({comb(len(mutations), order):.2e} combinations)")


if __name__ == "__main__":
    main()
