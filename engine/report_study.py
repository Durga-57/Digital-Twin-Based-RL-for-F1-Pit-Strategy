"""Generate the measured study report and final comparison charts."""
from pathlib import Path
import json
import gzip
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.research.data import ROOT,write_json

STUDY=ROOT/'output/rl-diagnosis'


def main():
    results=json.loads((STUDY/'evaluation.json').read_text())
    diagnosis=json.loads((STUDY/'step1/original-diagnostics.json').read_text())
    selection=results['selection']
    shap=json.loads((ROOT/'models/shap_verification.json').read_text())
    original=json.loads((ROOT/'models/archive/seven-feature-seed42/training_history.json').read_text())
    values=np.array([r['return_raw'] for r in original]); moving=np.convolve(values,np.ones(100)/100,'valid')
    lines=['# Double DQN diagnosis and retraining — simulator scenarios',
           '', 'No frontend files were changed. All performance values below refer to the open simulator, not real races.',
           '', '## Step 1 — original checkpoint, before changes', '',
           f"Training reward: previous 250 episodes {diagnosis['previous_250_return']:.2f}; last 250 {diagnosis['last_250_return']:.2f}. "
           f'The 100-episode moving average fell from {moving[-26]:.2f} to {moving[-1]:.2f} over the last 25 episodes. '
           'It was not steadily rising at termination; the training curve alone did not establish convergence.',
           '', '[Original reward plot](step1/original-training-reward.png). '
           '[Every original lap/action/state/Q-value](step1/original-lap-traces.csv).', '',
           'Original checkpoint: same 50 scenario seeds and simulator configuration for every method. '
           'DQN evaluation epsilon=0. Random uses a separate RNG so it cannot change simulator draws. '
           'Rule: pit when actual tyre age reaches 20, choose the cheapest available alternative compound over the next ten laps; '
           'obey mandatory-compound masks.', '',
           '| Circuit | Original DQN | Planner | Random legal | Age-20 rule |',
           '|---|---:|---:|---:|---:|']
    for record in diagnosis['results']:
        m=record['methods']
        lines.append(f"| {record['circuit']} | {m['dqn']['mean_position']:.2f} | {m['planner']['mean_position']:.2f} | {m['random']['mean_position']:.2f} | {m['rule']['mean_position']:.2f} |")
    lines+=['', 'Original stop-count distributions (count: scenarios):']
    traces=json.loads((STUDY/'step1/original-lap-traces.json').read_text())
    for record in diagnosis['results']:
        c=record['circuit']; m=record['methods']['dqn']
        local=[t for t in traces if t['circuit']==c]
        rate=np.mean([t['wear_sensitivity'] for t in local])
        lines.append(f"- {c}: {m['pit_count_distribution']}. Pit-lap frequencies: {m['pit_lap_distribution']}. "
                     f'Changing only the wear proxy among 0/0.5/1 changes the selected action in {100*rate:.1f}% of recorded states. '
                     f"Action frequencies (0 stay, 1 soft, 2 medium, 3 hard): {dict(Counter(t['action'] for t in local))}. "
                     'This is a local network sensitivity probe, not a reachable-history or causal test.')
    lines+=['', 'The agent beats uniform random, only narrowly beats the rule in Bahrain/Silverstone, '
            'and slightly loses to the rule in Monza. Extra stops and weak timing are visible in the logs; '
            'it does not simply ignore wear or always choose one action.', '',
            '## Step 2 — fixes and controlled validation measurements', '',
            'The versioned extended state adds actual tyre age/race length (without calibrated-age saturation), '
            'laps remaining, all three compound-use flags, three inventory counts, mandatory-compound status, '
            'pit loss and optional three-bit circuit identity. The old seven-feature API remains available. '
            'Fuel and tyre wear remain assumptions/proxies. Even this state does not expose every rival’s hidden state.', '',
            'Original points rewards gave identical zero terminal reward to P11–P20 and optimized expected points, '
            'not expected finishing position. The new linear terminal reward is 100 × (20 − final position), '
            'with optional 5 × (previous position − next position) shaping and +1 per lap. At gamma=1 and start P7, '
            'the shaped episode sum is exactly **laps + 100 × (20 − final position) + 5 × (7 − final position)**. '
            'Position cycles earn zero net shaping. Unit tests prove strict reward ordering; final rollouts verify the identity.', '',
            'Masks were already applied in the old evaluator and Double-DQN target. They are retained in exploration, '
            'greedy inference and online target selection. No illegal-action penalty is used by successful training transitions; '
            'an assertion fails if a learner selects an unavailable action. The legacy environment retains its defensive penalty.', '',
            'Gamma stays 1.0. Bellman targets divide all configured rewards by a common 2000 scale. '
            'The old scaling arithmetic was valid. One-, then five-step returns are compared; five-step replay is '
            'an uncorrected off-policy approximation. The old exploration prior accidentally assigned 0.08 to each pit action '
            '(about 20.7% total pit probability with four legal actions), rather than 0.08 in total. The corrected prior is '
            '92% stay out and 8% divided among available pit actions. Exploration decays to 3%; evaluation is always 0%.', '',
            'The old 100k buffer held all 80,500 transitions; there was no measured stale-buffer failure. '
            'The new 200k ring buffer replaces old entries and samples fresh uniform indices, with sample-age logs. '
            'Its throughput effect is measured separately; no isolated learning-quality improvement is claimed for changing storage.', '',
            'Eight predeclared validation-only runs used training seed 73, the same 16 validation scenarios per circuit, '
            '3500–6000 training episodes, validation every 500 episodes and four non-improving checks for stopping. '
            'Reported values are the validation-selected checkpoints. These single-seed ablations are exploratory, not multi-seed causal estimates.', '',
            '| Run | Change relative to | Validation mean position | Bahrain | Silverstone | Monza | Selected episode / trained |',
            '|---|---|---:|---:|---:|---:|---|']
    descriptions={'a_long_legacy':'Long old-state/old-reward control; new exploration/replay',
                  'b_state':'A + expanded state/circuit ID','c_linear':'B + linear all-position terminal reward',
                  'd_shaping':'C + telescoping position shaping','e_nstep':'D + five-step targets',
                  'f_low_lr':'E; learning rate 1e-4 instead of 3e-4',
                  'g_slow_target':'E; target update every 1000 instead of 250 updates',
                  'h_no_circuit':'E without circuit ID (17 vs 20 inputs)'}
    for row in selection['candidates']:
        m=row['per_circuit']
        lines.append(f"| {row['name']} | {descriptions[row['name']]} | {row['mean_position']:.3f} | "
                     f"{m['Bahrain']:.3f} | {m['Silverstone']:.3f} | {m['Monza']:.3f} | {row['best_episode']} / {row['trained_episodes']} |")
    lines+=['', f"Selected configuration: **{selection['selected']}**. Parameters: `{selection['config']}`. "
            'Configuration selection used no final-scenario outcomes. Final runs use the predeclared longer exploration decay and '
            '8000–20000 episode budget, five-check patience and best-validation checkpoint retention. [Sweep validation curves](sweep-validation.png).', '',
            '## Step 3 — five independent training seeds and separate final evaluation', '',
            'Seeds 11, 22, 33, 44 and 55 were trained from scratch. Each split below has 50 common simulator scenarios '
            'per circuit, shared by DQN, planner, random and rule. Development scenarios include the 16 used for validation. '
            'The final 50 seeds per circuit were opened only after configuration/checkpoint hashes and the representative export seed '
            'were locked. No tuning followed final results. These are scenario holdouts within training-calibrated circuits, '
            'not held-out real races, unseen circuits, or independent simulator fidelity validation.', '',
            'DQN ± values are **sample SD across five seed-level mean positions**. Controls have no learned seed; '
            'their scenario SDs and raw paired rows are in evaluation.json. Scenarios are not treated as independent training runs.', '',
            '| Split | Circuit | DQN mean ± seed SD | Planning baseline | Random legal | Age-20 rule | DQN − planner |',
            '|---|---|---:|---:|---:|---:|---:|']
    for split,result in results['sets'].items():
        for row in result['circuits']:
            m=row['methods']
            lines.append(f"| {split} | {row['circuit']} | {m['dqn']['mean']:.2f} ± {m['dqn']['seed_std']:.2f} | "
                         f"{m['planner']['mean']:.2f} | {m['random']['mean']:.2f} | {m['rule']['mean']:.2f} | {row['agent_minus_planner']:+.2f} |")
    lines+=['', '[Training/validation curves](final-learning-curves.png). [Pit-count and pit-lap comparison](pit-strategy-diagnostics.png).', '', 'Training/stopping details:', '',
            '| Seed | Trained episodes | Steps | Best episode | Validation position | Stop reason | Replay mean sampled age |',
            '|---|---:|---:|---:|---:|---|---:|']
    final_metadata=[]
    for seed in results['training_seeds']:
        m=json.loads((STUDY/'final'/f'seed-{seed}'/'training_metadata.json').read_text()); final_metadata.append(m)
        lines.append(f"| {seed} | {m['episodes']} | {m['steps']} | {m['best_episode']} | {m['validation_mean_position']:.3f} | "
                     f"{m['stop_reason']} | {m['replay']['mean_sampled_age']:.0f} transitions |")
    lines+=['', 'Best checkpoint need not be the final episode. A validation plateau means no ≥0.02-position improvement '
            'for five checks, not a proof of global convergence. Validation can overfit; the separate final scenarios measure '
            'that limited generalization. All final DQN trajectories satisfy the action masks and reward/position identity.', '',
            '## Step 4 — what the measurements support', '']
    for row in results['sets']['untouched']['circuits']:
        m=row['methods']['dqn']; delta=row['agent_minus_planner']
        status='meets the requested mean-gap-greater-than-seed-SD criterion' if row['superiority_criterion_met'] else 'does not establish superiority under the requested criterion'
        lines.append(f"- {row['circuit']}: {m['mean']:.2f} ± {m['seed_std']:.2f}, planner "
                     f"{row['methods']['planner']['mean']:.2f}; agent-minus-planner {delta:+.2f}; {status}.")
        lines.append(f"  The original single-seed checkpoint on these same final scenarios averaged "
                     f"{row['methods']['original_dqn']['mean']:.2f}. This is a controlled scenario comparison, "
                     'not a five-seed estimate for the old training method.')
    with gzip.open(STUDY/'final-lap-traces.json.gz','rt',encoding='utf8') as f:
        final_traces=json.load(f)
    from src.research.planning import planned_schedule
    from engine.train_rl import config_for
    models=json.loads((ROOT/'models/calibration.json').read_text())['models']
    timing=[]
    for model,row in zip(models,results['sets']['untouched']['circuits']):
        records=[r for run in row['methods']['dqn']['runs'] for r in run['rows']]
        mean_laps=[float(np.mean([r['pit_laps'][i] for r in records if len(r['pit_laps'])>i]))
                   for i in range(max(len(r['pit_laps']) for r in records))]
        sequences=Counter(tuple(l['action'] for l in r['laps'] if l['action'])
                          for r in final_traces if r['circuit']==row['circuit'])
        schedule=planned_schedule(model,config_for(model))['schedule']
        timing.append(dict(circuit=row['circuit'],mean_agent_pit_laps=mean_laps,
            planner_pit_laps=sorted(schedule),planner_compound_actions=[schedule[k] for k in sorted(schedule)],
            agent_compound_sequences=[dict(actions=list(k),count=v) for k,v in sequences.items()],
            mean_agent_minus_planner_seconds=float(np.mean([r['total_time'] for r in records])-
                np.mean([r['total_time'] for r in row['methods']['planner']['rows']]))))
    write_json(STUDY/'timing-audit.json',dict(scope='Post-hoc description of locked final trajectories; no tuning followed',circuits=timing))
    lines+=['','Measured residual timing differences on the same final scenarios:', '',
            '| Circuit | DQN mean pit laps | Planner pit laps | DQN − planner race time (s) | DQN pit compound sequences (action codes) |',
            '|---|---|---|---:|---|']
    for r in timing:
        lines.append(f"| {r['circuit']} | {', '.join(f'{x:.2f}' for x in r['mean_agent_pit_laps'])} | "
                     f"{r['planner_pit_laps']} | {r['mean_agent_minus_planner_seconds']:+.3f} | {r['agent_compound_sequences']} |")
    lines+=['', 'The planner and DQN use the same pit-compound sequence in all Silverstone/Monza trajectories and '
            '249/250 Bahrain trajectories. Remaining Bahrain/Monza losses therefore line up with residual stop-timing '
            'differences, not a persistent wrong-compound or illegal-action failure. This is post-hoc paired-scenario '
            'description; no model was retuned from it. The planner optimizes fitted pace plus green pit loss, not '
            'the complete stochastic traffic/field simulator. Silverstone’s later learned stop is 1.555 simulator '
            'seconds faster on average, but this audit does not isolate which model assumption produces that advantage.']
    lines+=['', 'The original logs support over-pitting and weak pit timing, not complete wear blindness. '
            'Missing history/inventory/circuit information and the points-versus-position objective mismatch were concrete code/design issues. '
            'The ablations above measure how these changes behaved in one tuning seed. Exact causes of residual '
            'learning/timing error (including function approximation or missing rival state) were not separately isolated. The planner directly solves the '
            'calibration-only scheduling problem, while DQN must estimate delayed action values from sampled trajectories. '
            'None of these experiments proves that the simulator is accurate enough to improve a real F1 strategy.', '',
            'Final DQN pit-count distributions across 250 rollouts per circuit:']
    for row in results['sets']['untouched']['circuits']:
        lines.append(f"- {row['circuit']}: {row['methods']['dqn']['pit_count_distribution']}. Full pit-lap distributions in evaluation.json; "
                     'every final lap/action/state/Q-value is in final-lap-traces.json.gz.')
    lines+=['', f"SHAP maximum reconstruction error: **{shap['max_additivity_error']:.3g}**, below 1e-6. "
            f"Exported checkpoint seed: **{results['checkpoint_lock']['representative_seed']}**, selected on validation before final evaluation. "
            'SHAP explains that checkpoint’s four Q outputs, not an ensemble or the legality mask. The background comes only from training trajectories.', '',
            'Original artifacts: models/archive/seven-feature-seed42. Retrained root artifacts: '
            'models/f1_dqn_model.pth, shap_explainer.joblib, evaluation.json, training_metadata.json and manifest.json. '
            'All five checkpoints, training/validation curves and source snapshots remain under output/rl-diagnosis/final.', '',
            '[Updated usage instructions](../../engine/README.md). '
            '[Machine-readable results](evaluation.json). [Frozen protocol](protocol.json). '
            '[Checkpoint lock before final evaluation](final-lock.json).', '']
    verification=json.loads((STUDY/'verification.json').read_text())
    lines += ['', f"Post-export verification: {verification['tests']} tests passed; original archive hashes, training source hashes, all five checkpoint hashes, common-scenario alignment and {verification['legal_dqn_rollouts_verified']} legal DQN rollouts verified. Fresh-process SHAP reconstruction error: {verification['fresh_process_shap_error']:.3g}.", '']
    (STUDY/'REPORT.md').write_text('\n'.join(lines),encoding='utf8')
    # Same-metric validation plot for all sweep candidates.
    fig,ax=plt.subplots(figsize=(12,5))
    for row in selection['candidates']:
        validation=json.loads((STUDY/'sweep'/row['name']/'validation.json').read_text())
        ax.plot([r['episode'] for r in validation],[r['mean_position'] for r in validation],label=row['name'])
    ax.set(xlabel='Episode',ylabel='Validation mean finishing position (lower better)',title='Validation-only sweep and ablations')
    ax.legend(ncol=2,fontsize=8); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(STUDY/'sweep-validation.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    for seed in results['training_seeds']:
        directory=STUDY/'final'/f'seed-{seed}'
        h=json.loads((directory/'training_history.json').read_text())
        v=json.loads((directory/'validation.json').read_text())
        a=np.array([r['return_raw'] for r in h])
        axes[0].plot(np.arange(100,len(a)+1),np.convolve(a,np.ones(100)/100,'valid'),label=str(seed))
        axes[1].plot([r['episode'] for r in v],[r['mean_position'] for r in v],label=str(seed))
    axes[0].set(xlabel='Episode',ylabel='100-episode average training return')
    axes[1].set(xlabel='Episode',ylabel='Validation mean finishing position')
    for ax in axes: ax.grid(alpha=.2); ax.legend(title='Training seed')
    fig.tight_layout(); fig.savefig(STUDY/'final-learning-curves.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for i,row in enumerate(results['sets']['untouched']['circuits']):
        old_rows=row['methods']['original_dqn']['rows']
        old=dict(pit_count_distribution={str(k):v for k,v in Counter(len(r['pit_laps']) for r in old_rows).items()},
                 pit_lap_distribution={str(k):v for k,v in Counter(l for r in old_rows for l in r['pit_laps']).items()})
        new=row['methods']['dqn']
        x=np.arange(6)
        axes[0,i].bar(x-.2,[old['pit_count_distribution'].get(str(k),0)/50 for k in x],.4,label='Original')
        axes[0,i].bar(x+.2,[new['pit_count_distribution'].get(str(k),0)/250 for k in x],.4,label='Retrained')
        axes[0,i].set(title=row['circuit'],xlabel='Stops per rollout',ylabel='Fraction of rollouts')
        old_laps={int(k):v/50 for k,v in old['pit_lap_distribution'].items()}
        new_laps={int(k):v/250 for k,v in new['pit_lap_distribution'].items()}
        axes[1,i].plot(sorted(old_laps),[old_laps[k] for k in sorted(old_laps)],label='Original')
        axes[1,i].plot(sorted(new_laps),[new_laps[k] for k in sorted(new_laps)],label='Retrained')
        for j,lap in enumerate(row['methods']['planner']['rows'][0]['pit_laps']):
            axes[1,i].axvline(lap,color='black',ls='--',label='Planner pit lap' if j==0 else None)
        axes[1,i].set(xlabel='Pit before lap',ylabel='Pit events / rollout')
    for ax in axes.ravel(): ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(STUDY/'pit-strategy-diagnostics.png',dpi=160); plt.close(fig)
    print(STUDY/'REPORT.md')


if __name__=='__main__':
    main()
