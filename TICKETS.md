# TICKETS.md

Every piece of open work, as a GitHub issue on
[sagnikc395/seq-level-temporal-saes](https://github.com/sagnikc395/seq-level-temporal-saes/issues).
`PLAN.md` says what the project is; this says who does what next.

**Rules.** One ticket, one deliverable, one verification gate — with a
known-answer case and a must-fail case (`PLAN.md 8`). Every ticket's inputs are
already in the repo or synthetic, so no ticket blocks on another person's run.
A gate is never weakened to pass: a failing gate keeps the issue open with the
failure recorded in it.

Branch per person (`d/measure`, `h/steer`, `s/discover`), PR into `main`, and
the PR quotes the gate command and its output.

## Stage 0 — shared contracts

Frozen interfaces, the activation cache, the pre-registration. Everything else is written against these, or against the fixture, so nobody waits.

| # | Ticket | Owner | Hypothesis |
|---|---|---|---|
| [#1](https://github.com/sagnikc395/seq-level-temporal-saes/issues/1) | Extend tiny_acts.npz fixture with token ids and doc boundaries | Sagnik | — |
| [#2](https://github.com/sagnikc395/seq-level-temporal-saes/issues/2) | Freeze the behavior-record schema and ship a validator | Sagnik | — |
| [#3](https://github.com/sagnikc395/seq-level-temporal-saes/issues/3) | Cache Pythia-160M layer-8 Pile activations (50M + 150M tokens) | Sagnik | — |
| [#4](https://github.com/sagnikc395/seq-level-temporal-saes/issues/4) | Trim configs to the proposal's scope (Pythia-160M, 16k, K_max=8) | Sagnik | — |
| [#5](https://github.com/sagnikc395/seq-level-temporal-saes/issues/5) | Pre-register the thresholds and decision rules for H1–H4 | Sagnik | — |
| [#6](https://github.com/sagnikc395/seq-level-temporal-saes/issues/6) | Freeze results/stage{1,2,3}/*.csv schemas and teach make_tables.py to read them | Sagnik | — |

## Stage 1 — measurement (H1)

Is the information actually spread over positions? Behaviors, probes, the gap, and the unlabelled versions (lag lift, context correction, epiplexity).

| # | Ticket | Owner | Hypothesis |
|---|---|---|---|
| [#7](https://github.com/sagnikc395/seq-level-temporal-saes/issues/7) | Behavior dataset: multi-token entities being written | Deepesh | H1 |
| [#8](https://github.com/sagnikc395/seq-level-temporal-saes/issues/8) | Behavior dataset: structural commitments (open quote, open bracket, announced list) | Deepesh | H1 |
| [#9](https://github.com/sagnikc395/seq-level-temporal-saes/issues/9) | Behavior dataset: the point where the text switches language | Deepesh | H1 |
| [#10](https://github.com/sagnikc395/seq-level-temporal-saes/issues/10) | Behavior dataset: rhyme planning, plus the AxBench concept control set | Deepesh | H1 |
| [#11](https://github.com/sagnikc395/seq-level-temporal-saes/issues/11) | Probe trainer: single-position, window (K ∈ {2,4,6,8}), and matched control | Deepesh | H1 |
| [#12](https://github.com/sagnikc395/seq-level-temporal-saes/issues/12) | Compute Δ_K with bootstrap CIs, swept over layers | Deepesh | H1 |
| [#13](https://github.com/sagnikc395/seq-level-temporal-saes/issues/13) | Stage 1 table and figure: Δ_K vs K per behavior and layer | Deepesh | H1 |
| [#14](https://github.com/sagnikc395/seq-level-temporal-saes/issues/14) | Lag lift C_ij(τ) over a token-level BatchTopK SAE, with a shuffled null | Deepesh | H1 |
| [#15](https://github.com/sagnikc395/seq-level-temporal-saes/issues/15) | Replicate context correction: diagonal vs high-lift pairs at matched weight count | Deepesh | H1 |
| [#16](https://github.com/sagnikc395/seq-level-temporal-saes/issues/16) | Epiplexity go/no-go: natural vs shuffled token order | Deepesh | H1 |

## Stage 2 — intervention (H2, H3)

Eight arms at one norm budget, judged on success and coherence; plus the regeneration profile that decides whether later positions are a separate causal object.

| # | Ticket | Owner | Hypothesis |
|---|---|---|---|
| [#17](https://github.com/sagnikc395/seq-level-temporal-saes/issues/17) | Residual-stream injection hooks for generation, with norm accounting | Harish | H2 |
| [#18](https://github.com/sagnikc395/seq-level-temporal-saes/issues/18) | Difference-in-means directions: single v and window W | Harish | H2 |
| [#19](https://github.com/sagnikc395/seq-level-temporal-saes/issues/19) | Arms registry: all eight arms, every one norm-matched | Harish | H2 |
| [#20](https://github.com/sagnikc395/seq-level-temporal-saes/issues/20) | Generation harness and the AxBench-style judge (concept success + fluency) | Harish | H2 |
| [#21](https://github.com/sagnikc395/seq-level-temporal-saes/issues/21) | α sweep and the success–coherence AUC per arm | Harish | H2 |
| [#22](https://github.com/sagnikc395/seq-level-temporal-saes/issues/22) | H3 regeneration metric R_τ after first-slice-only injection | Harish | H3 |
| [#23](https://github.com/sagnikc395/seq-level-temporal-saes/issues/23) | Wire T-SAE and Persistent-SAE feature directions in as arm 6 *(stretch)* | Harish | H2 |
| [#24](https://github.com/sagnikc395/seq-level-temporal-saes/issues/24) | Conv-SAE kernel arm (arm 7) and the kernel-selection rule | Harish | H4 |

## Stage 3 — discovery (H4)

The causal Conv-SAE: positions, burn-in, sparsity budget, the K=1 identity gate, the runs, and the temporal-use diagnostics.

| # | Ticket | Owner | Hypothesis |
|---|---|---|---|
| [#25](https://github.com/sagnikc395/seq-level-temporal-saes/issues/25) | Drop the attention sink and apply the fixed activation scale c | Sagnik | H4 |
| [#26](https://github.com/sagnikc395/seq-level-temporal-saes/issues/26) | Burn-in exclusion: one position set G = {14 … 254} for every model and every K | Sagnik | H4 |
| [#27](https://github.com/sagnikc395/seq-level-temporal-saes/issues/27) | Fixed sparsity budget: k̄ = 20/K, with the measured write count checked to ±10% | Sagnik | H4 |
| [#28](https://github.com/sagnikc395/seq-level-temporal-saes/issues/28) | Inference-time global threshold θ, and causality on the threshold path | Sagnik | H4 |
| [#29](https://github.com/sagnikc395/seq-level-temporal-saes/issues/29) | Re-establish the K=1 identity gate on positions G and the new scale | Sagnik | H4 |
| [#30](https://github.com/sagnikc395/seq-level-temporal-saes/issues/30) | Train the K sweep on Pythia-160M layer 8 (with the smoke gate first) | Sagnik | H4 |
| [#31](https://github.com/sagnikc395/seq-level-temporal-saes/issues/31) | Stage 3 core metrics → results/stage3/core.csv | Sagnik | H4 |
| [#32](https://github.com/sagnikc395/seq-level-temporal-saes/issues/32) | Temporal-use diagnostics: lag differences and the fading-direction fraction | Sagnik | H4 |
| [#33](https://github.com/sagnikc395/seq-level-temporal-saes/issues/33) | Export learned kernels for Stage 2 arm 7 in a frozen schema | Sagnik | H4 |
| [#34](https://github.com/sagnikc395/seq-level-temporal-saes/issues/34) | Stretch: repeat the main comparison on Gemma-2-2B layer 12 *(stretch)* | Sagnik | H4 |

## Writeup

Each owner writes their own stage from the CSVs; no hand-typed numbers.

| # | Ticket | Owner | Hypothesis |
|---|---|---|---|
| [#35](https://github.com/sagnikc395/seq-level-temporal-saes/issues/35) | Draft intro, problem framing, and the hypothesis table | Sagnik | — |
| [#36](https://github.com/sagnikc395/seq-level-temporal-saes/issues/36) | Draft the related-work section | Harish | — |
| [#37](https://github.com/sagnikc395/seq-level-temporal-saes/issues/37) | Draft the Stage 1 section: the information gap | Deepesh | H1 |
| [#38](https://github.com/sagnikc395/seq-level-temporal-saes/issues/38) | Draft the Stage 2 section: intervention, H2 and H3 | Harish | H2, H3 |
| [#39](https://github.com/sagnikc395/seq-level-temporal-saes/issues/39) | Draft the Stage 3 section and the limitations | Sagnik | H4 |

## Load

| Owner | Tickets | Stage |
|---|---|---|
| Deepesh (`deepeshparpani`) | 11 | 1 — measurement |
| Harish (`Sykarius`) | 10 | 2 — intervention |
| Sagnik (`sagnikc395`) | 18 | 0 + 3 — contracts and discovery |

## Where the code goes

```
src/stsae/measure/   Stage 1   Deepesh    stubs raising NotImplementedError("#N")
src/stsae/steer/     Stage 2   Harish     stubs, plus clamping.py (implemented)
src/stsae/models/    Stage 3   Sagnik     batchtopk | tsae | conv  (implemented)
src/stsae/data/      Stage 3   Sagnik     windows, activation shards, behavior schema
src/stsae/train/     Stage 3   Sagnik     config resolution + training loop
src/stsae/eval/      Stage 3   Sagnik     core.py (health), motifs.py (temporal use)
analysis/            all                  results/*.csv -> LaTeX
```

Each stub's docstring states its contract and its issue number, so the ticket
and the file agree without anyone reading the other's code.
