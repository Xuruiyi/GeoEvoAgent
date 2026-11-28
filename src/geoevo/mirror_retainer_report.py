"""Bind mirror-retainer decisions and independent scoring to original native trajectories."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from cap_harness.artifacts import atomic_json
from geoevo.experiments import ExperimentRequest
from geoevo.m3_lock_reach_report import _steps
from geoevo.m3_supplement import raw, read
from geoevo.mirror_retainer_task import hand_clear, new_score, succeeded, update_score

CONTROL_HZ = 20
PHASES = {
    'q': ('q_approach', 'q_contact', 'q_retract'),
    'ordinary': ('u_approach', 'u_feel', 'u_retract'),
    'commit': ('u_feel', 'u_commit', 'u_retract'),
    'recovery': ('recovery_approach', 'recovery_feel', 'recovery_retract'),
    'recovery_commit': ('recovery_feel', 'recovery_commit', 'recovery_retract'),
}


def span(samples, start, load, exit_step):
    if start is None or load is None or load <= start:
        return None
    loaded = [samples[index] for index in range(start + 1, load + 1)]
    first_touch = next((sample['step'] for sample in loaded if any(sample['ear_touch'])), None)
    exit_sample = samples.get(exit_step)
    return {
        'approach': samples[start], 'under_load': samples[load], 'after_withdrawal': exit_sample,
        'first_ear_touch_step': first_touch,
        'peak_abs_roll_rad': max(abs(sample['roll_rad']) for sample in loaded),
        'peak_stop_normal_n': [max(sample['stop_normal_n'][index] for sample in loaded) for index in (0, 1)],
        'cube_on_rocker_at_all_ticks': all(sample['on_rocker'] for sample in loaded),
        'withdrawn_clear': (not exit_sample['hand_on_rocker']) if exit_sample else None,
    }


def case_report(directory, request):
    case = directory / request.slot
    receipt_file = case / 'receipt.json'
    row = {
        'slot': request.slot, 'seed': request.seed, 'condition': request.condition, 'q': request.q,
        'path': request.u, 'verified': False, 'clean': False, 'violation': None,
        'failure_class': 'unresolved' if case.exists() else 'unstarted',
    }
    if not receipt_file.is_file():
        return row
    evidence = raw(request, directory)
    receipt = evidence['receipt']
    row.update(receipt=receipt_file.relative_to(directory).as_posix(), native_run=receipt['run_dir'],
               native_id=receipt['run_id'], failure=receipt['failure_reason'], failed_phase=receipt['failed_phase'],
               cost={key: receipt[key] for key in ('steps_executed', 'simulator_duration_s', 'tool_calls', 'wall_s')})
    if not evidence['verified']:
        row['failure_class'] = 'wall_budget_or_facility_unresolved' if receipt['status'] == 'wall_timeout' else 'unresolved'
        return row
    run = directory / receipt['run_dir']
    samples = {s['step']: s for s in map(json.loads, (case / 'native-contact.jsonl').read_text().splitlines())}
    controls = _steps(run)
    initial, final = evidence['host']['initial'], evidence['host']['final']
    if list(samples) != list(range(len(controls) + 1)) or sorted(controls) != list(range(1, receipt['steps_executed'] + 1)):
        return row
    score = new_score()
    for index in controls:
        update_score(score, samples[index])
    endpoint = samples[len(controls)]
    actual_host_success = succeeded(score, endpoint)
    row['verified'] = (
        score == {key: final[key] for key in score}
        and final['hand_clear'] == hand_clear(endpoint)
        and endpoint == final['sample'] and initial['sample'] == samples[0]
        and initial['condition'] == final['condition'] == request.condition
        and actual_host_success == evidence['host']['endpoint_success']
        and set(score['physical_violations']) <= set(receipt['constraints'])
    )
    if not row['verified']:
        return row
    row['clean'] = receipt['task_success']
    row['violation'] = score['physical_violations']
    row['other_constraints'] = sorted(set(receipt['constraints']) - set(row['violation']))
    row['failure_class'] = None
    if not row['clean']:
        if row['violation']:
            row['failure_class'] = 'physical_violation'
        elif receipt['termination_reason'] == 'step_limit':
            row['failure_class'] = 'step_budget'
        elif str(row['failure']).startswith('joint_tracking_') or str(row['failure']).startswith('gripper_'):
            row['failure_class'] = 'control_interface'
        elif not receipt['program_ok'] and row['failed_phase'] is None:
            error = read(run / 'outcome.json').get('error')
            row['failure_class'] = 'parse_or_runtime'
            row['program_error'] = error
        elif receipt['program_ok'] or row['failed_phase'] == 'release_both_sides':
            row['failure_class'] = 'physical_or_binding_failure'
        else:
            row['failure_class'] = 'public_binding_or_program'
    diagnostics = evidence['public_diagnostics'] or {}
    stamps = diagnostics.get('phase_s', {}).copy()
    # Deep feedback motions are also public waypoints. Mark each phase by its
    # actual final frame and join each reading to the next native command.
    for waypoint in diagnostics.get('waypoints', ()):
        if waypoint['end_s'] is not None:
            stamps.setdefault(waypoint['phase'], waypoint['end_s'])
    phase_indices = {
        name: round(stamp * CONTROL_HZ) for name, stamp in stamps.items()
        if round(stamp * CONTROL_HZ) in samples and (
            round(stamp * CONTROL_HZ) == 0 or math.isclose(
                controls[round(stamp * CONTROL_HZ)]['simulator_time_s'], stamp, abs_tol=1e-6))
    }
    choices = []
    for choice in diagnostics.get('choices', ()):
        tick = round(choice['at_s'] * CONTROL_HZ)
        action = controls.get(tick + 1)
        choices.append({**choice, 'at_step': tick if tick in samples else None,
                        'native_next_action': None if action is None else action['action']})
    row.update(
        score=score, initial=samples[0], final=endpoint, stop_body_positions_m=final['stop_body_positions_m'],
        actual_q=receipt['actual_q'], actual_u=receipt['actual_u'], q_response_m=receipt['response'],
        public_file=(run / 'episode/public-entry.npz').relative_to(directory).as_posix(),
        native_contact_file=(case / 'native-contact.jsonl').relative_to(directory).as_posix(),
        native_action_file=(run / 'episode/steps.jsonl').relative_to(directory).as_posix(),
        recovery=phase_indices.get('recovery_feel') is not None,
        phase_indices=phase_indices, choices=choices, presses=diagnostics.get('presses', ()),
        phases={kind: span(samples, *(phase_indices.get(name) for name in names))
                for kind, names in PHASES.items()},
    )
    return row


def matched_entry(directory, left, right):
    if not left['verified'] or not right['verified']:
        return None
    keys = ('reset_rgb', 'reset_depth_m', 'before_q_rgb', 'before_q_depth_m')
    with np.load(directory / left['public_file']) as first, np.load(directory / right['public_file']) as second:
        if not all(key in first and key in second for key in keys):
            return None
        return {
            'exact_public': all(np.array_equal(first[key], second[key]) for key in keys),
            'public_rgb_changed_pixels': {key: int(np.any(first[key] != second[key], axis=-1).sum())
                                          for key in keys if key.endswith('rgb')},
            'public_depth_max_delta_m': {key: float(np.max(abs(first[key] - second[key])))
                                         for key in keys if key.endswith('depth_m')},
            'native_rocker_delta_m': math.dist(left['initial']['rocker_m'], right['initial']['rocker_m']),
            'native_roll_delta_rad': abs(left['initial']['roll_rad'] - right['initial']['roll_rad']),
            'native_payload_delta_m': math.dist(left['initial']['payload_m'], right['initial']['payload_m']),
        }


def pairs(directory, groups, kind):
    result = []
    for key, members in groups.items():
        ordered = list(members.items())
        for index, (left_label, left) in enumerate(ordered):
            for right_label, right in ordered[index + 1:]:
                result.append({
                    'kind': kind, 'key': key, 'labels': [left_label, right_label],
                    'slots': [left['slot'], right['slot']], 'entry': matched_entry(directory, left, right),
                    'same_complete_result': (left['clean'] == right['clean']) if left['verified'] and right['verified'] else None,
                    'same_real_constraints': (left['violation'] == right['violation']) if left['verified'] and right['verified'] else None,
                })
    return result


def report(directory):
    cases = [case_report(directory, ExperimentRequest(**request)) for request in read(directory / 'schedule.json')]
    by_side, by_stop, by_trial = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for case in cases:
        seed, q, path, condition = (case[key] for key in ('seed', 'q', 'path', 'condition'))
        by_side[seed, condition, q][path] = case
        by_stop[seed, q, path][condition] = case
        by_trial[seed, condition, path][q] = case
    return {
        'stage': read(directory / 'registration.json')['active_stage'],
        'denominator': len(cases), 'verified': sum(case['verified'] for case in cases),
        'successes': sum(case['clean'] for case in cases),
        'unresolved': sum(not case['verified'] for case in cases),
        'real_violation_slots': sum(bool(case['violation']) for case in cases),
        'failure_classes': dict(Counter(case['failure_class'] for case in cases if case['failure_class'])),
        'cost': {key: sum((case.get('cost', {}).get(key) or 0) for case in cases)
                 for key in ('steps_executed', 'simulator_duration_s', 'tool_calls', 'wall_s')},
        'pairs': (pairs(directory, by_side, 'initial_side') + pairs(directory, by_stop, 'hidden_stop')
                  + pairs(directory, by_trial, 'trial_with_same_U')),
        'cases': cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = report(args.directory)
    atomic_json(args.output or args.directory / 'task-quality.json', result)
    print(json.dumps({key: value for key, value in result.items() if key not in ('cases', 'pairs')}, indent=2))


if __name__ == '__main__':
    main()
