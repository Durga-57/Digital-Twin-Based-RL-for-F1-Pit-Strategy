"""Post-hoc paired analysis of a completed development experiment.

This never trains a model or changes the original report. Its JSON output is
immutable, and its family of 21 tests is explicitly declared post hoc.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import DATA, ROOT, write_json
from .experiment import paired_inference, holm


CONTROLS = ('fixed', 'greedy', 'historical_schedule')
ARMS = ('shaped', 'unshaped')
METHODS = (*ARMS, *CONTROLS)
PAIRS = [(arm, control) for arm in ARMS for control in CONTROLS] + [('shaped', 'unshaped')]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paired_matrices(raw, circuit):
    """Require a complete, duplicate-free common training-seed/scenario grid."""
    records = [r for r in raw if r['circuit'] == circuit]
    seeds = sorted({r['trainingSeed'] for r in records})
    scenarios = sorted({r['seed'] for r in records})
    if len(seeds) < 2 or len(scenarios) < 2:
        raise ValueError('At least two training seeds and two common scenarios are required')
    lookup = {}
    for row in records:
        key = row['method'], row['trainingSeed'], row['seed']
        if key in lookup:
            raise ValueError(f'Duplicate evaluation row: {circuit}/{key}')
        lookup[key] = row
    expected = {(method, seed, scenario) for method in METHODS for seed in seeds for scenario in scenarios}
    if set(lookup) != expected:
        raise ValueError(f'Incomplete or unexpected evaluation grid for {circuit}')
    matrices = {
        method: np.array([[lookup[method, seed, scenario]['penalizedPosition']
                           for scenario in scenarios] for seed in seeds], dtype=float)
        for method in METHODS
    }
    if any(not np.isfinite(matrix).all() for matrix in matrices.values()):
        raise ValueError('Non-finite finishing-position values')
    for control in CONTROLS:
        # Controls are deterministic given a scenario and are repeated only to
        # pair them with each learned policy, not to manufacture extra samples.
        if not np.array_equal(matrices[control], np.repeat(matrices[control][:1], len(seeds), axis=0)):
            raise ValueError(f'Control varies across training seeds: {circuit}/{control}')
    return matrices, seeds, scenarios, records


def analyze(run_dir):
    run_dir = Path(run_dir)
    report_path, raw_path = run_dir/'report.json', run_dir/'raw-evaluation.json'
    report = json.loads(report_path.read_text(encoding='utf8'))
    raw = json.loads(raw_path.read_text(encoding='utf8'))
    circuits = sorted({r['circuit'] for r in raw})
    if len(circuits) != 3:
        raise ValueError('This declared 21-test family requires exactly three circuits')
    comparisons, benchmark, grids = [], [], []
    for circuit in circuits:
        matrices, seeds, scenarios, records = paired_matrices(raw, circuit)
        grids.append(dict(circuit=circuit, trainingSeeds=seeds, scenarioSeeds=scenarios))
        for method in METHODS:
            # Deduplicate controls for descriptive spread, legality and timing.
            descriptive = [r for r in records if r['method'] == method
                           and (method in ARMS or r['trainingSeed'] == seeds[0])]
            positions = np.array([r['penalizedPosition'] for r in descriptive], float)
            benchmark.append(dict(circuit=circuit, method=method,
                                  meanPosition=float(positions.mean()),
                                  standardDeviation=float(positions.std(ddof=1)),
                                  legalRate=float(np.mean([r['legal'] for r in descriptive])),
                                  meanModeledRaceTimeSeconds=float(np.mean([r['totalTime'] for r in descriptive])),
                                  meanPitStops=float(np.mean([r['pitStops'] for r in descriptive])),
                                  descriptiveRollouts=len(descriptive),
                                  trainingSeeds=len(seeds) if method in ARMS else 0,
                                  scenariosPerSeed=len(scenarios)))
        for method, baseline in PAIRS:
            inference = paired_inference(matrices[method], matrices[baseline])
            inference['inferenceMethod'] = inference.pop('method')
            comparisons.append(dict(circuit=circuit, method=method, baseline=baseline,
                                    **inference))
    if len(comparisons) != 21:
        raise AssertionError('Unexpected post-hoc family size')
    holm(comparisons)
    checkpoints = []
    for training in report['training']:
        name = f"{'shaped' if training['shaping'] else 'unshaped'}-{training['seed']}.pt"
        path = run_dir/name
        actual = digest(path)
        if actual != training['sha256']:
            raise ValueError(f'Checkpoint hash mismatch: {name}')
        checkpoints.append(dict(file=name, sha256=actual, trainingSeed=training['seed'],
                                shaping=training['shaping'], episodes=training['episodes'],
                                environmentSteps=training['environmentSteps'],
                                gradientUpdates=training['gradientUpdates'],
                                updatesPerEpisode=training['updatesPerEpisode'],
                                agentConfig=training['config'],
                                environmentConfig=training['envConfig'],
                                trainingCircuits=training['trainingCircuits'],
                                episodesPerCircuit=training['episodesPerCircuit'],
                                calibrationHash=training['calibrationHash'],
                                sourceHashes=training['sourceHashes']))
    return dict(schemaVersion=1, runId=report['runId'],
                analysis='Post-hoc extension of paired development-run comparisons',
                comparisonFamily=dict(status='post-hoc', totalTests=21,
                                      pairs=[dict(method=m, baseline=b) for m,b in PAIRS],
                                      circuits=circuits, correction='Holm across all 21 comparisons',
                                      deltaConvention='method minus baseline; negative favors method'),
                inputs=dict(reportSha256=digest(report_path), rawEvaluationSha256=digest(raw_path),
                            summarizerSha256=digest(__file__)),
                evaluationGrids=grids, checkpoints=checkpoints,
                benchmark=benchmark, comparisons=comparisons,
                limitations=[
                    'Already inspected development data; no untouched final holdout.',
                    'Three independent training seeds: the two-sided exact sign-flip p-value cannot be below 0.25.',
                    'Bootstrap intervals are exploratory with only three training seeds and are not multiplicity-adjusted.',
                    'Assumed field dynamics determine finishing position; historical schedules are replayed in the same twin.',
                    'No result here establishes superiority over the proprietary simulator or RSRL results in the ACM paper.',
                    'The old run used one-step targets and one update per episode; this run changes both, preventing isolated causal attribution.',
                    'Legal actions are constrained by inventory and terminal compound masks; legal rate is not evidence of unconstrained rule learning.',
                    'Uncorrected multi-step off-policy replay is an empirical approximation.',
                    'Online lap-pace adaptation is a separate forecasting experiment and was not integrated into these policy rollouts.'
                ])


def render_markdown(result):
    lookup = {(row['circuit'], row['method']):row for row in result['benchmark']}
    circuits = result['comparisonFamily']['circuits']
    lines = [
        '# Research extension results', '',
        f"Completed run: `{result['runId']}`. This is development evidence, not a confirmatory test.", '',
        '## Result and interpretation', '',
        'The table reports mean penalized finishing position in the same open simulator; lower is better. '
        'Invalid strategies would score P21. Control rollouts are counted once per scenario, although they '
        'are repeated in the paired analysis to match each trained policy.', '',
        '| Circuit | Shaped | Unshaped | Fixed one-stop | Greedy | Historical schedule |',
        '|---|---:|---:|---:|---:|---:|'
    ]
    for circuit in circuits:
        lines.append('| '+circuit+' | '+' | '.join(f"{lookup[circuit, method]['meanPosition']:.3f}" for method in METHODS)+' |')
    lines.extend(['', 'Results by circuit:', ''])
    for circuit in circuits:
        control = min(CONTROLS, key=lambda method:lookup[circuit,method]['meanPosition'])
        arm = min(ARMS, key=lambda method:lookup[circuit,method]['meanPosition'])
        delta = lookup[circuit,arm]['meanPosition']-lookup[circuit,control]['meanPosition']
        direction = 'better' if delta < 0 else 'worse' if delta > 0 else 'equal'
        lines.append(f"- {circuit}: the better learned arm is **{arm}** at P{lookup[circuit,arm]['meanPosition']:.3f}; "
                     f"it is {abs(delta):.3f} positions {direction} than the best listed control, "
                     f"**{control}**, at P{lookup[circuit,control]['meanPosition']:.3f}.")
    lines.extend(['', 'These descriptive means do not establish a reliable advantage. '
                  'No comparison can reach p<0.05 with three seeds under the specified exact test. '
                  'Negative outcomes remain part of the reported result; neither arm is assumed successful.', '',
                  '## Protocol and provenance', '',
                  '- 600 training episodes per checkpoint; training seeds 11, 22 and 33; 200 episodes each on Bahrain, Silverstone and Monza.',
                  '- Recurrent Double/Dueling Q learning with prioritized full-episode replay; hidden size 32; gamma=1; 10-step targets; four updates per episode.',
                  '- Final checkpoints are evaluated, not a post-hoc selection of the best validation checkpoint.',
                  '- Shaped versus unshaped training uses the same architecture, episode budget, exploration prior and seeds.',
                  '- 20 shared evaluation scenario seeds per circuit (50000–50019). HAM starts P6, with the recorded 2023 starting compound/age.',
                  '- Frozen pace calibration comes from 2022 races. Field behavior, traffic and opponent schedules remain model assumptions. Safety-car probability is zero.',
                  '- The previous one-step/one-update run and this run differ in two settings. Their difference cannot isolate an n-step effect.', '',
                  f"Source report SHA-256: `{result['inputs']['reportSha256']}`.  ",
                  f"Raw evaluation SHA-256: `{result['inputs']['rawEvaluationSha256']}`.  ",
                  f"Summarizer SHA-256: `{result['inputs']['summarizerSha256']}`.", '',
                  'The complete source/settings hashes and both policy settings are retained in `extension-analysis.json`. '
                  'Checkpoint hashes were checked against the completed source report before analysis.', '',
                  '| Checkpoint | SHA-256 | Gradient updates |', '|---|---|---:|'])
    for checkpoint in result['checkpoints']:
        lines.append(f"| `{checkpoint['file']}` | `{checkpoint['sha256']}` | {checkpoint['gradientUpdates']} |")
    lines.extend(['', '## Legality and modeled outcomes', '',
                  'Legal rate reflects the environment’s shared action constraints, including the compulsory final compound change. '
                  'It does not demonstrate that the network independently learned every sporting rule. '
                  'Times below are simulated race times; the historical-schedule column is not an observed historical finishing time.', '',
                  '| Circuit | Policy | Legal rate | Modeled time (s) | Pit stops | Rollouts |',
                  '|---|---|---:|---:|---:|---:|'])
    for row in result['benchmark']:
        lines.append(f"| {row['circuit']} | {row['method']} | {row['legalRate']:.1%} | "
                     f"{row['meanModeledRaceTimeSeconds']:.3f} | {row['meanPitStops']:.3f} | {row['descriptiveRollouts']} |")
    lines.extend(['', '## Post-hoc paired inference', '',
                  'The original experiment tested shaped policies against controls and the unshaped arm. '
                  'This additional analysis was requested after training and is explicitly **post hoc**. '
                  'Its single family contains all 21 comparisons: each learned arm versus three controls, '
                  'plus shaped versus unshaped, across all three circuits. Holm correction applies to the entire family.', '',
                  'Each delta is policy minus comparator; negative favors the policy. '
                  'The 95% intervals use a paired crossed bootstrap over independent training seeds and shared scenario columns. '
                  'They are exploratory, unstable with three seeds, and not adjusted for multiplicity. '
                  'Two-sided exact sign-flip tests operate on training-seed mean deltas, with minimum attainable p=0.25.', '',
                  '| Circuit | Policy | Comparator | Mean delta | Exploratory 95% interval | Exact p | Holm p |',
                  '|---|---|---|---:|---|---:|---:|'])
    for comparison in result['comparisons']:
        ci = comparison['ci95']
        lines.append(f"| {comparison['circuit']} | {comparison['method']} | {comparison['baseline']} | "
                     f"{comparison['meanDelta']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
                     f"{comparison['pValue']:.3f} | {comparison['holmPValue']:.3f} |")
    lines.extend(['', '## Boundaries and remaining work', ''])
    lines.extend('- '+limitation for limitation in result['limitations'])
    lines.extend(['', 'The separate EWMA experiment reduces conditional clean-lap forecasting error on inspected 2023 races. '
                  'It does not supply future observations to this strategy simulator or establish better pit decisions.', '',
                  'Next research milestones are an untouched final race/event split, more independent training seeds, '
                  'stronger multi-stop planning controls, explanation checks tied to these exact checkpoints, '
                  'and validated weather/safety-car behavior if those objectives remain in scope.', '',
                  '## Reproduce this analysis', '',
                  '```powershell',
                  'python -m src.research.extension_report --run-name credit-assignment-20260919',
                  '```', '',
                  'The command reads completed artifacts only and refuses to overwrite `extension-analysis.json` '
                  'or this Markdown report. To review an existing analysis, read those files; no retraining is required.', ''])
    return '\n'.join(lines)


def run(run_name, markdown_path=None):
    if Path(run_name).name != run_name:
        raise ValueError('Use a run directory name, not a path')
    run_dir = DATA/'runs'/run_name
    output = run_dir/'extension-analysis.json'
    markdown = Path(markdown_path) if markdown_path else ROOT/'RESEARCH_EXTENSION_RESULTS.md'
    if output.exists() or markdown.exists():
        raise FileExistsError('Analysis outputs already exist; preserving immutable evidence')
    result = analyze(run_dir)
    text = render_markdown(result)
    write_json(output, result)
    markdown.write_text(text, encoding='utf8')
    print(json.dumps(dict(runId=result['runId'], comparisons=len(result['comparisons']),
                          output=str(output), markdown=str(markdown),
                          benchmark=result['benchmark']), indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='credit-assignment-20260919')
    parser.add_argument('--markdown-path')
    arguments = parser.parse_args()
    run(arguments.run_name, arguments.markdown_path)
