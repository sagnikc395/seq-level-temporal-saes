# Steering test 1: result (job 10616, read after the two follow-ups were frozen)

Rule: [RULE.md](RULE.md). Exploratory; decides nothing about H2 or H4. Gates 1 to 5 passed. 706 of 4,096 Conv atoms were eligible; of the 200
sampled, **199 are ramp-shaped and 1 oscillatory**, so this is a test of ramp kernels.

## Verdict by the frozen rule
| Claim | Ordered effect, trajectory minus arm | Fluency cost, trajectory minus arm | Said? |
|---|---|---|---|
| Kernel order steers better than one repeated slice (`static_tau0`) | +1.025 [+0.451, +1.454], BH 0.0035 | +0.0009 [+0.0005, +0.0013] | **No**: fluency interval wholly above zero |
| Better than a BatchTopK direction (`static_batchtopk`) | +2.157 [+1.608, +2.953], BH 0.0003 | +0.0019 [+0.0013, +0.0025] | **No**: same reason |
| Any steering at all (beats `random_kernel`) | +3.817 [+2.817, +5.414], BH 0.0003 | -0.0036 [-0.0051, -0.0022] | Yes |

The fluency differences are about a thousandth of a nat. The rule set no size threshold, and it is not relaxed after the fact.

## What the other numbers show
- **Against `static_tau0` the gap is mixed at weak strengths and large at strong ones.** Ordered effect by strength g = 0.5, 1, 2, 4, 8: trajectory
  1.49, 3.50, 5.63, 5.49, 1.06; static_tau0 1.38, 3.84, 6.13, 3.94, -3.26. At g = 1 and 2 the repeated slice is higher. At 4 and 8 the repeated
  slice breaks down and the trajectory holds up better.
- **On the pooled effect (the secondary) the order does not help.** trajectory - static_tau0 -0.292 [-0.783, +0.028]; trajectory -
  time_averaged -0.724 [-1.056, -0.461], so the kernel's average direction, repeated, does better there.
- Order within the kernel matters for the offset-specific score: trajectory - shuffled_tau +1.253 [+0.988, +1.574] on ordered, -0.012
  [-0.105, +0.156] on pooled.
- The ordered targets come from the Conv motif's own firings, which favours the Conv arms over `static_batchtopk` (stated in the rule).
- Ramp kernels put more energy in the later slots. Whether that, rather than a changing direction, drives a gain is what follow-up B's
  `static_profile` arm tests.
