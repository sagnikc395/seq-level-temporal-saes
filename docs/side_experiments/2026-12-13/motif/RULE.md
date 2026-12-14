# Positive control: can Conv learn planted 4-step motifs? Rule fixed 2026-12-13 before any run.

**Why.** synth/ showed Conv does not integrate context from a persistent hidden state, which reconstruction does not reward. It planted no
fixed motif. This plants exactly what Conv is built for, so a Conv win is by construction and is NOT evidence of an advantage. It tests
whether our implementation and training can learn multi-slot kernels at all (on Pythia frequent kernels collapse to about 1.4 slots).

**Data.** d=40; 10 motifs x 4 steps = 40 orthonormal directions. Motif onsets independent Bernoulli(0.05) per position, one magnitude
|N(1,0.15)| per occurrence, occurrences overlap additively. 0.5 onsets and about 2 active directions per position. Length 64, positions
14..60 scored. **Negative control** ("loose"): the same 40 directions fire independently at the same rate (0.05), no motif.

**Arms**, equal parameters (M x K = 40, the registered rule): Conv K=4 M=10 causal and non-causal at 0.5 codes per position (2 writes);
BatchTopK M=40 at 0.5 codes (same picks) and at 2 codes (same writes). Seeds 0,1,2. Training as synth.py (8,000 steps).

**Read** (all three seeds). "Learns motifs" = mean over the 10 planted motifs of the best |cos| between the flattened 4 x d planted
trajectory and any flattened Conv kernel >= 0.90. "Uses them" = Conv FVE minus BatchTopK-at-0.5-codes FVE > +0.10 on motif data and not on
loose data. Same-writes comparison (BatchTopK at 2 codes) is reported: a tie is expected, both can be near 1.
**Predicted** (guess): causal Conv learns and uses the motifs; BatchTopK at 2 codes ties it.

**Added before launch (review).** Measured codes per position at evaluation are reported. Gate: if BatchTopK at 2 codes has FVE < 0.90 on
motif or loose data, the recipe is not working at this size and the run is void. **If Conv does not learn motifs** (cos < 0.90), every Conv
result inherits that, including the Pythia slot collapse, and it is reported at once. **If it does**, the collapse to about 1.4 slots on
Pythia reflects the data, not the implementation. A same-writes tie is expected, so this cannot show a budget-matched advantage.
