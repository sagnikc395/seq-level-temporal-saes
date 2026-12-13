# Conv with faster revival: seeds 1 and 2 at 50M. Written before they ran

Same as `runs50` convK4-dead1m (seed 0: FVE 0.7797, live 0.55, against 0.7333 with dead_after 10M), seeds 1 and 2, launched with the frozen
`diag_budget.sbatch`. Compared with the same seed at 10M: 0.7356 (seed 1) and 0.7373 (seed 2).
- Prediction: FVE 0.775 to 0.785 each, live fraction 0.50 to 0.60.
- "Faster revival raises Conv's FVE" is said only if all three seeds gain more than 0.02. Mean and range are reported.
- This says nothing new about Conv against BatchTopK: the BatchTopK k=20 run with the same change exists for seed 0 only.
