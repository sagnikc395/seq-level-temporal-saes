# Steering follow-ups: result (job 10630). Rule: [RULE.md](RULE.md), frozen before test 1 was read

Exploratory; decides nothing about H2 or H4. All gates passed. **No claim is met in A or B.**

## A. Targets chosen by BatchTopK (200 atoms, 187 distinct Conv partners)
| conv_trajectory minus | ordered effect | fluency cost |
|---|---|---|
| bt_static | +0.394 [0.071, 0.734], BH 0.020 | +0.0019 [0.0008, 0.0032] (wholly above zero, so no claim) |
| conv_static_tau0 | +1.533 [1.288, 1.787] | +0.0014 [0.0009, 0.0019] |
| bt_random | +2.621 [2.166, 3.090] | +0.0017 [0.0001, 0.0033] |

bt_static beats bt_random (+2.228, BH 0.0003), so steering is shown. Pooled effect, conv_trajectory - bt_static: -0.302 [-0.602, +0.012].
- Against BatchTopK the lead was +2.16 on Conv-chosen targets (test 1) and +0.39 on BatchTopK-chosen ones: much of test 1's margin was who chose
  the targets.
- The +0.39 average comes from the strongest setting. Ordered effect at g = 0.5, 1, 2, 4, 8: conv 1.02, 1.91, 2.50, 1.62, -2.27; bt_static
  0.92, 2.45, 3.77, 1.48, -5.81. At g = 1 and 2 the BatchTopK atom is higher.

## B. Generated text (100 Conv motifs, 32 greedy tokens)
Fluency score = the unsteered model's loss on the generated text, minus the same without injection. **Lower means that model finds the text more
likely**, which can mean more fluent or more repetitive. trajectory minus each arm:

| trajectory minus | target-token rate | fluency score |
|---|---|---|
| static_tau0 | -0.0113 [-0.0149, -0.0077] | -0.133 [-0.155, -0.116] |
| static_batchtopk | -0.0055 [-0.0087, -0.0022] | -0.120 [-0.136, -0.104] |
| static_profile | -0.0029 [-0.0050, -0.0008] | -0.050 [-0.120, -0.013] |
| random_kernel | +0.0088 [0.0050, 0.0126] | +0.011 [-0.005, 0.029] |

**By the frozen rule no claim is met.** The kernel steers (beats random). Averaged over the fixed strength grid it puts fewer target tokens in
the text than each repeated-direction arm.

**Post hoc, not credited: at equal disruption the arms are about level.** At the same norm the kernel pushes more gently at every strength (g = 2:
fluency score 0.070 against 0.290 for static_tau0), so the grid average compares different disruption levels. Interpolating between strengths,
target-token rate at a fluency score of 0.20: trajectory 0.022, static_tau0 0.022, static_batchtopk 0.022, static_profile 0.020; at 0.41:
0.036, 0.039, 0.030, 0.033. So: **no advantage shown**, rather than "steers worse".

- The fluency score can reward repetition (repeated text is predictable). The rule said the opposite; the rule is left as frozen and this is the
  correction, noted in the run log before B's numbers were read. No tokens were saved, so repetition was not measured.
- Targets come from the Conv motif, which should favour the trajectory; it still showed no advantage.
