# PITWALL review walkthrough

Select Silverstone. Use the verified recurrent checkpoint and the saved Silverstone simulator scenario for this walkthrough.

1. **Twin Validation.** Point to the dashed diagonal on the predicted-versus-observed scatter plot. Each point is a clean green-flag lap from Silverstone 2023. The calibration used 2022 data. On 782 held-out laps, mean absolute error was 1.90 seconds and mean signed error was +1.85 seconds. Say, “The twin captures clean-lap pace with a measurable slow bias. This check covers lap time on the retained laps.”
2. **Decision Lab.** Use the replay slider to select lap 27. Say, “At the start of lap 27 the simulated car is P7 on 26-lap-old mediums. All four actions are legal. The agent ranks Stay out highest at 2.7370, followed by Pit hard at 2.6949. The 0.0421 difference is an estimated return gap.” TimeSHAP attributes that gap relative to the reference rollout. The tyre-age contribution is −0.0044, which slightly shifts the score toward pitting hard.
3. **Counterfactual branches.** Compare the estimated returns with the simulated outcomes. Say, “If I change only the action at this decision and let the same agent continue, hard tyres produce P13 in this scenario. Staying out produces P17 and takes 26.74 seconds longer. The model chose to wait, and the simulator gives us a way to see the cost of that choice.”
4. **Car Engineering.** Open the 3D viewer at the same replay position. It shows the W17 reference geometry and the model's medium compound at lap 27. Show the fitted tyre-pace comparison. If there is time, use **Next Pit** to show the fitted-tyre indicator change to hard. At Silverstone this is the required final-lap stop.

| Lap 27 action | Model Q-value | Counterfactual simulated finish | Simulated elapsed time |
|---|---:|---:|---:|
| Stay out | 2.7370 | P17 | 4,920.84 s |
| Pit soft | 2.6811 | P14 | 4,907.97 s |
| Pit medium | 2.6181 | P20 | 4,940.30 s |
| Pit hard | 2.6949 | P13 | 4,894.10 s |

The counterfactual branches share the fixed simulator scenario and follow the same recurrent policy after the selected action. The table describes one simulated decision. Use **Experiments** for policy-level comparisons.
