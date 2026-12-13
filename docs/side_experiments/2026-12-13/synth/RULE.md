# Planted multi-token structure: can Conv recover it at all? Rule fixed 2026-12-13 before any run.

**Why.** No Conv advantage shown on Pythia. On data with known temporal structure the two explanations separate: the architecture/training
cannot use context, or layer 8 has little structure at the K scale. Re-implemented from Manning-Coe et al. 2026 (TempBench), sec. 4 and
their repo's generators (read, not downloaded). Synthetic: says nothing about Pythia.

**Data.** Sequence length 64, scored positions 14..60. Magnitudes |N(1,0.15)|, orthonormal directions, chains p01=pi(1-rho), p10=(1-pi)(1-rho).
- Denoising: 20 chains, d=40, rho=0.7, pi=0.5, emission hit rate 0.625, off rate 0. Target: hidden state s_t.
- Coupling: 10 chains (rho=0.9, pi=0.05), 20 emissions, d=256, hit rate 0.5, n_parents in {5, 10}. Targets: decoder directions of chains.

**Arms** (width 40, same codes per position k, as in the paper; NOT our registered budget: Conv K=4 has 4x parameters and writes):
bt = BatchTopK (ConvSAE K=1); conv4c = causal Conv K=4; conv4n = non-causal Conv K=4 (no next-token leak issue here: no language model).
No T-SAE arm (no T-SAE runs). k grid: Denoising {1,2,3,5,8,12}, Coupling {1,2,5,8}. Seeds 0,1,2 (world and init).
Training: 8,000 steps, 16 sequences per step, Adam 3e-4 with 1,000 warmup, dead threshold 200k positions, AuxK 1/32 with k_aux=d/2.

**Metrics.** Denoising: R2 of ridge (alpha=1) from the code at t to s_t, mean over 20 chains; eval sequences split 60/20/20
(fit, choose k per arm and seed, report). Window control: bt codes at the same positions conv can see (causal t-3..t; non-causal t-1..t+2),
concatenated. Reference lines: the same ridge on raw x_t (ceiling for a one-token model) and on the raw window.
Coupling: gAUC = area under fraction of chain directions with max |cos| >= threshold (50 thresholds), atom direction = mean over slots
(paper's convention); best k per arm and seed.

**Gates.** Denoising: bt test R2 (seed mean) >= 0.33 (paper's per-token SAE: 0.36). Coupling n_parents=10: bt gAUC (seed mean) lower at k=8
than at k=1 (paper's trend). A failed gate voids that task's comparison. A task where bt gAUC >= 0.97 is at ceiling and is not read.

**Reading**, per Conv arm, all three seeds required:
- "Uses context" (denoising): conv R2 minus raw-x_t ceiling > +0.02.
- "Beats one token": conv minus bt > +0.02 (R2 or gAUC).
- "Beats the window control" (denoising): conv minus window control > +0.02.
Otherwise "no advantage shown". Reported only: R2 to the emission a_t, single-latent correlations, eAUC, max-over-slots gAUC, the
"covering code" (mean code of the kernels that write onto t) against bt codes averaged over the same positions, live atoms, codes per position.

**Predicted** (guess): conv beats one token on denoising by a little, stays below the window control; no coupling advantage.

**Deviation from the paper, added before launch.** Their 10M-token dead threshold never fires within 8.2M positions, so their AuxK was in
effect off. Ours (200k) fires, for every arm alike. The result table shows measured codes per position at each arm's chosen k.
