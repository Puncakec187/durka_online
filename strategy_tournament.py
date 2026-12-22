"""Offline, paired-seat evaluation against a trusted local strategy snapshot.

A snapshot contains strategy.py, draw_phase.py, live_turns.py and, when
used, opponent_model.py and ismcts.py. Both
versions share the same rules, observation sequence and endgame engine.
Run: py -3 strategy_tournament.py ../baseline --deals 500 --workers 4
Use --tune to compare margins and check the winner on separate deals.
This reports proposed settings only. It never writes to the running bot.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import strategy_eval

_players = {}
# (high-card pickup margin, low-card pickup margin, cover bias, lead/throw bias)
TRIALS = (
    (-1.0, 1.0, 0.65, 1.30),
    (-1.0, 1.0, 0.35, 0.55),
    (-2.0, -0.75, 0.80, 0.80),
    (-2.0, -0.75, 0.35, 0.55),
)


def _load(folder, name):
    spec = spec_from_file_location(name, folder / (name + ".py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _policy(folder, margins=None):
    rules = _load(folder, "strategy")
    if margins is not None:
        rules.PICKUP_MARGINS = margins[:2]
        rules.COVER_MARGIN, rules.ATTACK_MARGIN = margins[2:]
    rules.draw_phase = _load(folder, "draw_phase")
    if (folder / "opponent_model.py").is_file():
        rules.opponent_model = rules.draw_phase.opponent_model = _load(folder, "opponent_model")
    if (folder / "ismcts.py").is_file():
        rules.draw_phase.ismcts = _load(folder, "ismcts")
    turns = _load(folder, "live_turns")
    turns.strategy = rules

    class Player(rules.TableMemory):
        choose = staticmethod(turns.turn)

    return Player


def _init(candidate, baseline, margins):
    _players.update(new=_policy(candidate, margins), old=_policy(baseline))


def _pair(seed, left, right):
    def fresh(name):
        return _players[name]() if name in _players else name

    a = strategy_eval.duel(seed, fresh(left), fresh(right))
    b = strategy_eval.duel(seed, fresh(right), fresh(left))
    if a is None or b is None:
        raise RuntimeError(f"Unfinished deal {seed}: {left} vs {right}")
    return int(a > 0) + int(b < 0)


def _batch(task):
    start, size, opponent = task
    values = []
    for seed in range(start, start + size):
        # Playing the exact deterministic baseline against itself is a split.
        prior = 1 if opponent == "old" else _pair(seed, "old", opponent)
        values.append((prior, _pair(seed, "new", opponent)))
    return values


def compare(candidate, baseline, start, deals, opponent="old", workers=4, margins=None):
    if min(deals, workers) < 1:
        raise ValueError("Positive deal and worker counts required")
    tasks = [(start + i, min(8, deals - i), opponent) for i in range(0, deals, 8)]
    t = perf_counter()
    with ProcessPoolExecutor(
        workers, initializer=_init, initargs=(candidate, baseline, margins)
    ) as pool:
        results = [row for batch in pool.map(_batch, tasks) for row in batch]
    # Two seat assignments from the same shuffle are correlated.
    shifts = [50 * (after - before) for before, after in results]
    margin = 1.96 * stdev(shifts) / sqrt(deals) if deals > 1 else None
    return dict(opponent=opponent, start=start, deals=deals, games_per_version=2 * deals,
                baseline_wins=sum(b for b, a in results), candidate_wins=sum(a for b, a in results),
                delta_pp=round(mean(shifts), 3),
                margin95_pp=round(margin, 3) if margin is not None else None,
                seconds=round(perf_counter() - t, 1))


def tune(*, start, deals, **params):
    """Rank on identical shuffles. The validation result never selects a winner."""
    rows = []
    for margins in TRIALS:
        result = compare(start=start, deals=deals, margins=margins, **params)
        rows.append((margins, result))
    selected, _ = max(rows, key=lambda row: row[1]["candidate_wins"])
    validation = compare(start=start + deals, deals=deals, margins=selected, **params)
    return dict(trials=rows, selected=selected, validation=validation)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("--candidate", type=Path, default=Path(__file__).parent)
    cli.add_argument("--start", type=int, default=2000000)
    cli.add_argument("--deals", type=int, default=100)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--opponent", choices=("old", "pairs", "careful", "previous"), default="old")
    cli.add_argument("--tune", action="store_true")
    args = vars(cli.parse_args())
    run = tune if args.pop("tune") else compare
    print(run(**args))
