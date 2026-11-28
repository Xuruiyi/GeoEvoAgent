"""Charge and execute a frozen physical panel against the current batch ledger."""

import argparse
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo import m3_supplement, open_budget
from geoevo.open_pilot import _stage_lock


def run(root, directory, allocation):
    root, directory = root.resolve(), directory.resolve()
    directory.relative_to(root)
    with _stage_lock(root):
        if (root / 'budget.json').is_file():
            raise ValueError('Use a new authorized batch to replay a closed panel')
        config = m3_supplement.read(directory / 'registration.json')
        pilot = m3_supplement.read(root / open_budget.CONFIG)
        stage = config['active_stage']
        requests = m3_supplement.register(config, stage, directory)
        approval = m3_supplement.read(directory / 'activation.json')
        if approval['stage'] != stage or approval['allocation'] != allocation or not approval['basis']:
            raise ValueError('The stage needs its registered physical or recovery basis')
        if config['limits']['workers'] > pilot['concurrency']['simulation_max']:
            raise ValueError('The configured concurrency exceeds the batch limit')
        open_budget.check_seeds(root, (slot.seed for slot in requests))
        cases = [directory / slot.slot for slot in requests if not (directory / slot.slot).exists()]
        if not cases:
            return m3_supplement.execute(config, requests, directory)
        entries = open_budget._entries(root)
        for case in cases:
            key = case.relative_to(root).as_posix()
            if entries.get(key, {}).get('state') == 'admitted':
                open_budget.release_unsubmitted(root, case)
        status = open_budget.inspect(root)
        if status['unresolved_attempts'] or any((directory / slot.slot).is_dir()
                                               and not (directory / slot.slot / 'receipt.json').is_file()
                                               for slot in requests):
            raise ValueError('Reconcile native identity and terminal/partial trajectories before continuing')
        if len(cases) > min(status['physical_remaining_uncommitted'],
                            status['project_physical_remaining_uncommitted']):
            raise ValueError('Batch or project balance cannot cover the current stage')
        atomic_json(directory / 'prelaunch-balance.json', status)
        open_budget.admit(root, allocation, cases)
        return m3_supplement.execute(config, requests, directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('allocation')
    args = parser.parse_args()
    result = run(args.root, args.directory, args.allocation)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get('unresolved_slots'):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
