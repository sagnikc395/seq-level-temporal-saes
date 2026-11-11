# Stage 1 (H1) results note

Written by Deepesh, 2026-11-11. This is the plain-English explanation that the Stage 1 issue comments link to. Short version: we ran the H1 test as planned, on two model variants, and the answer is **inconclusive**. We also found that the test itself had weaknesses, which we describe below.

## What we asked

Does a reader that sees 4 tokens in a row decode a behavior better than the best reader that sees only 1 token? We tested this on Pythia-160m, layer 8. The "gain" is the 4-token reader's score minus the best 1-token reader's score (a score of 0.5 is chance, 1.0 is perfect). We decided in advance that the gain must be at least **0.03** and statistically solid to count as a pass. Only structural and entities count toward the verdict; language switch is information only.

## What happened

| Behavior | Deduped model | Non-deduped model | Outcome |
|---|---|---|---|
| Structural | +0.018 (range +0.004 to +0.032) | +0.029 (range +0.015 to +0.042) | Positive and not zero, but below the 0.03 bar on both |
| Entities | excluded | excluded | One token alone already scores 0.973 / 0.975, over our 0.97 ceiling, so there is no room to show a gain |
| Language switch | −0.005 | −0.004 | Cannot show a gain by design (see below) |

**H1 is inconclusive on both model variants.** We did not change the bar after seeing results. The two variants use the same test items and differ only in the model, so agreement between them is a robustness check, not an independent replication. Each test set was read once.

## What we found about the test itself

After the run, an independent design review looked at whether the test could have answered the question at all:

- **Language switch can't work for H1.** Before the switch point the two classes look identical, and the label depends on a relation between two positions that a simple reader cannot see.
- **Structural looks like "the same signal repeated", not "different information at different positions".** A reader that simply averages the 4 tokens does at least as well as one that treats them separately, and later positions are about as informative as earlier ones. We checked this on the training data only: the direction that separates the classes is almost identical at every position.
- **We never showed the test can detect a gain when one exists.** We had negative checks (chance-level readers score 0.5), but no check where we plant a known gain and see whether we find it. The pass rule also only passes about half the time at a true gain exactly equal to the bar, and the 0.03 bar was not derived from what Stage 2 or 3 need.
- **A "regularization at the edge" warning** comes from the layer-0 sanity probes, not from the layer-8 numbers that decide the result. At layer 8 every probe used in the result chose an interior setting.

## Checks we ran afterwards

- We recomputed every reported gain independently from the saved scores. They match exactly; our own confidence ranges agree within ±0.001.
- We measured how much each position's class direction differs (training data only). Structural and the persistence control use one direction everywhere; entities uses different directions at different positions.
- A planted-gain calibration (plant a known gain in real activations, see how much we recover) is **running**; results will be added here.

All of these are exploratory. None of them changes the verdict.

## What we are not claiming

Not "H1 is refuted" and not "no multi-position information exists". The honest summary is: not supported, not refuted, and the test's sensitivity is not yet shown.

## What we suggest next (for discussion)

- Treat H1 as input to Stage 2 and Stage 3 rather than a gate. Stage 3's go/no-go is the epiplexity comparison (#16, #47).
- Choose Stage 2 behaviors with a rule we agree on before any data, using the per-position direction check, not by waiting for an H1 redo.
- Redo H1 only if the planted-gain check shows the test was insensitive, and then with a built-in positive control, a bar justified by that check, and a behavior designed for order-dependent information.

## For the record

- Code and settings: commit `f5f67f1` on branch `d/measure` (not pushed). Locked settings: `FREEZE.yaml` (non-deduped) and `FREEZE.deduped.yaml` (deduped). Models pinned by commit hash.
- Deduped model: `EleutherAI/pythia-160m-deduped` @ `582159a2`. Non-deduped: `EleutherAI/pythia-160m` @ `50f5173d`.
- Result files and logs are kept on the COOK cluster and in Deepesh's local notes; ask if you want a copy.
