# Partial execution review | Bahrain 2023

1. Open PITWALL. It starts on **Bahrain, lap 21**. Click **Run Bahrain Simulation**. Say “Hamilton made two stops in the recorded race, at the end of laps 12 and 30. Our audited checkpoint also makes two stops, but it calls for hard tyres before laps 21 and 25. The first model stop is later than the recorded first stop, and the second is earlier.” Wait for **Backend run complete · checkpoint and lap trace matched**. The saved run is available as a fallback.
2. At **Lap 21 · Pit hard**, point to **Strategy command** and **Alternative outcomes**. Say “The simulated car is P9 on used softs. Staying out is legal. The agent chooses hard, and its continuation finishes P11. Waiting at this decision gives P13 and costs about 9.27 simulated seconds. Medium is effectively tied with hard.”
3. Click **Open Digital Twin · Lap 21 → Tyre Pace Comparison → Compare Policy Set**. Say “This is the same pre-decision simulator state. The pace model compares our 23-lap-old softs with the hard set the policy selected. It holds the driver, lap and fuel assumption fixed. The fit estimates about 2.94 seconds per lap of local pace gain, and shows an extrapolation warning because both tyre ages are outside the fitted ranges. The comparison excludes the 24.66-second pit loss. The race branches include the stop and everything that follows.” The 3D car is a visual reference for the simulated tyre state.
4. Click **Back to Race Workstation · Lap 21 → Lap 25 · Pit hard**. Say “Four laps later, the agent calls for hard again. This time our branch test shows soft would be 4.27 simulated seconds quicker and finish P10 instead of P11. The system makes a decision and gives us a way to challenge it.”
5. Click **View Twin Validation**. Say “We fitted Bahrain pace on 2022 data and measured 1.04 seconds per lap mean absolute error on 889 clean green laps in 2023. It ran about 0.81 seconds slow on average. That measures pace accuracy. The simulator uses synthetic opponents, simplified traffic and green-flag conditions for this replay, so the real P5 is historical context for the simulated P11.”

**Why did the model perform poorly?** “There are two separate findings. First, the simulation simplifies the real race, so the P5-to-P11 gap combines differences in the field, race conditions and pit decisions. Second, we can see a policy weakness inside the twin itself. On lap 25 it ranks hard first, but soft wins the same-state simulation. In the broader Bahrain benchmark the shaped policy averages P16.50, compared with P11.60 for unshaped and P8.65 for the greedy baseline. A pit costs time immediately and its payoff can arrive many laps later. The model has to learn that trade-off from simulator reward, where decisive pit actions are rare and the position reward comes mainly at the finish. That is a plausible mechanism. The shaped-versus-unshaped difference is measured, but the experiment does not isolate how much each training or simulator choice caused the gap.”

| Component | What we actually executed | What the evidence supports |
|---|---|---|
| Historical data and pace fit | FastF1 timing, stint reconstruction and fitted compound/age pace terms. | Recorded stops and tyre sequence are inspectable. Bahrain held-out pace error is 1.04 s MAE on 889 clean laps. Passing, pit dynamics and race classification were outside that validation. |
| Digital twin | Simulated lap-by-lap pace, pit loss, tyre inventory, gaps and finishing position. | Reproducible state and same-scenario branches. The fitted pace comparison reports extrapolation. Car geometry and airflow are illustrative. |
| Recurrent RL | Six audit checkpoints: three seeds with shaping and three without, 600 simulator episodes and 2,372 gradient updates per checkpoint. Live Bahrain inference uses shaped seed 11 and verifies the entire saved lap trace. | Learns and executes voluntary calls. Selected Bahrain P11 is an example. Across the benchmark it trails the simpler controls. |
| Decision explanations | Four legal action scores plus TimeSHAP and simulator counterfactuals computed and saved for the two Bahrain stops. The Bahrain run button recomputes the policy trace and verifies it against that evidence. | Inspectable policy scores and what-if results. TimeSHAP describes score contributions. The tree surrogate has limited fidelity on non-forced decisions. |
| Separate pace forecast experiment | Frozen 2024 clean-lap test with causal driver offset adaptation. | Pooled MAE fell from 2.580 s to 0.858 s across the three tested circuits. This is a separate pace result and does not establish better pit strategy. |

## Alternate Silverstone demo

Open **Mid-race pit demo** in the workstation. This is a selected replay from the same training audit using seed 22. Both the original seed-11 replay and this seed-22 replay use Silverstone scenario `20230709`, the same P7 grid slot and the same initial tyres. Seed 22 was selected after inspecting the available checkpoints because it illustrates a voluntary mid-race stop.

1. **Run Seed-22 Policy** reloads the trained weights and reruns the 52 laps plus the decision branches. The saved evidence loads immediately when you open the panel. Leave it on screen if the server is unavailable.
2. **Before lap 31**, say “The simulated car is P7 on 21-lap-old hards. Staying out is available. The trained agent ranks a fresh set of hards highest.” Show the four scores. The two highest scores are close: 2.5562 for hard and 2.5547 for staying out.
3. **Same-lap alternatives** show that hard and staying out both finish P13, with staying out about 0.03 seconds faster. Soft finishes P15 and medium P19. Every branch changes just the lap-31 decision and then follows the same seed-22 agent. The agent chooses to pit, and the branch test shows how much that exact choice matters. Open the TimeSHAP disclosure to show the inputs contributing to the score difference.
4. **Race outcome comparison** shows that seed 22 pits before laps 10 and 31 and finishes P13, 26.87 simulated seconds ahead of seed 11 (P17) and 16.96 ahead of the recorded schedule in the twin (P14). The planner (P6) is still 25.33 simulated seconds faster than seed 22. Hamilton's real result was P3 under the recorded race conditions.

**Opening line** “At Silverstone, would you keep running on 21-lap-old hards or box for a fresh set? We’ll run our trained model and compare its call with the three other actions from the same race state.”

**Closing line** “We have a trained policy making its own pit call and a simulator that can test the alternatives. This selected checkpoint finishes ahead of the original agent in this scenario. The multi-scenario experiments tell us how much confidence to put in a broader improvement.”

## Original seed-11 replay for comparison

**Scope:** Silverstone 2023, Hamilton, one verified policy checkpoint, one fixed simulator scenario (`20230709`). Demonstrate the workflow from race context to a policy decision, a comparison of alternative calls, and a benchmark. The policy still needs improvement and the simulator does not reproduce the historical race.

**Opening line:** “Put yourself on the pit wall before lap 27. Our simulated Hamilton is P7 on 26-lap-old mediums. Should we stay out or pit for hard tyres? I’ll show you what our agent chose, how we can inspect that choice, and what changes if we make a different call.”

| Time | What to show | What to say |
|---|---|---|
| 0:00–0:45 | **Race Workstation.** Point to the recorded timing tower and the separate model lane. Show the recorded safety-car and pit-entry events. Start **Run Silverstone Simulation** if already rehearsed. | “The recorded lane gives us the real race context. The simulated lane is where we can change decisions and measure their effects under controlled assumptions.” |
| 0:45–2:00 | **Decision Lab → Replay lap 27.** Pause and point to position, tyre age, and the top two action scores. Briefly show TimeSHAP. | “All four actions are available. Stay out scores 2.7370, and pit hard scores 2.6949. These are estimated returns. TimeSHAP shows how inputs contributed to the score difference.” |
| 2:00–3:00 | **Counterfactual strategy branches.** Compare the **Stay out** and **Pit hard** cards. | “We change the lap-27 action, keep the same starting state and simulator seed, and let the same agent drive the remaining decisions. Staying out leads to P17. Pitting for hard here leads to P13 and is 26.74 seconds quicker in this simulation. The agent missed a better option in this scenario.” |
| 3:00–4:15 | **Race Workstation → Race Debrief.** Show the four result cards. | “Hamilton finished P3 in the actual race. In the same simulated race, the learned policy finished P17, Hamilton’s recorded schedule finished P14, and the pace-based planner finished P6. These are separate comparisons: the race supplies context, and the three twin runs compare strategies.” |
| 4:15–5:00 | **Twin Validation** if time permits. Close on the next experiment. | “On 782 held-out clean laps, average absolute pace error was 1.90 seconds. That measures clean-lap pace accuracy. Next I’d compare pit timing and race time against the planner across paired scenarios, while checking sensitivity to long-stint pace and safety-car assumptions.” |

### Debrief numbers

| Run | Finish | Stop | What this tells us |
|---|---:|---|---|
| Actual race | P3 | Medium → soft; pit entry at end of lap 33 | Observed outcome with the real field and safety car. |
| Learned policy in twin | P17 | Medium → hard before lap 52 | Waited until the simulator required a compound change. |
| Recorded schedule in same twin | P14 | Medium → soft before simulated lap 34 | Same schedule, simulated field; 9.91 simulated seconds quicker than the policy. |
| Calibration planner in same twin | P6 | Medium → hard before lap 2 | Fits pace plus green-flag pit loss; 52.20 simulated seconds quicker than the policy. Its long hard stint includes 24 laps outside the calibrated tyre-age range. |

**If asked why lap 2:** The planner optimizes a simplified pace and pit-loss objective. Its P6 makes it a useful simulator baseline, and the long extrapolated stint is a reason to test its assumptions before treating the call as credible for the real race.

**If asked whether the policy generalizes:** Silverstone is a training circuit for the policy, and this particular demonstration is retrospective. Open **Experiments** for the paired multi-scenario results; the single replay and the separate Double DQN timing study are different experiments.

**If asked what was executed:** With the backend running, the button loads the trained checkpoint, performs fresh inference, and verifies the trace against the saved decision evidence. The decision explanations and branch results are saved experiment artifacts. Playback and scrubbing display the loaded trace.

### Rehearsal and fallback

The live browser rehearsal used dashboard port **3000** and backend port **8766** because an older instance was already listening on the default ports. The browser showed **Fresh run matched the saved evidence** after running the checkpoint.

From the repository root, start the backend in one PowerShell terminal:

```powershell
.\myenv\Scripts\python.exe -m src.research.training_server --port 8766
```

Start the dashboard in a second PowerShell terminal:

```powershell
Set-Location src/dashboard
$env:PITWALL_API_PORT = '8766'
npm.cmd run race -- --port 3000
```

Open [PITWALL](http://127.0.0.1:3000/) and choose **Mid-race pit demo → Run Seed-22 Policy**. If the backend fails, the demo panel loads the saved verified run and you can use the same walkthrough. Say, “This is a saved execution of the verified checkpoint.” Keep a screenshot of the lap-31 decision and the outcome cards as a final fallback.
