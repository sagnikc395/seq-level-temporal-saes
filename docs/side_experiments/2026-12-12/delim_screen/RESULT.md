# Delimiter-order dev screen: result (rule v2, dev pairs 0..399 only)

Source: `dev_result.json` (produced by `screen.py`, rule sha256 01d63cfb5ec834b2c26c4799a85a0169b1a1592ca51a652867a114135463cf80). **Not eligible at any filler distance; no d is selected.** Holdout pairs 400-999 were never scored.

| d (extra filler words) | G0 tokenization | G1 preference | G2 reader | G3 patching ceiling |
|---|---|---|---|---|
| 0 | pass | **fail**: acc A 0.245, B 1.000; mean L: A -0.70, B +3.20 | **fail** (ceiling): best single 1.000, window 1.000, control 1.000, G 0.0002 | **fail**: F_window 0.0035 |
| 8 | pass | **fail**: acc A 0.175, B 1.000; mean L: A -1.05, B +2.82 | **fail** (ceiling): best single 1.000, window 1.000, control 0.982, G 0.0184 [0.0118, 0.0257] | **fail**: F_window 0.0030 |
| 24 | pass | **fail**: acc A 0.147, B 0.958; mean L: A -1.06, B +1.55 | **fail** (ceiling): best single 0.989, window 0.991, control 0.861, G 0.1298 [0.1084, 0.1528] | **fail**: F_window 0.0070 |

Harness checks passed at every d: patching o1 through the `}` gives F_span = 1.0 (rule: within 0.01 of 1); self-patch changes nothing (max |delta| = 0). So the three failures are results, not harness faults.

## Reading (as pre-written in RULE_v2.md; no redesign)
- **G2 ceiling.** The opener order is linearly decodable at AUROC 0.98-1.00 from hook-9 activations at any single filler position, even 28 tokens after the openers. A single position already carries all of it, so the task cannot test whether information is spread over several positions. The d = 24 gap G = 0.13 is **not** read: the best single position is above the 0.97 ceiling, and the control falls to 0.861 because each donor slot carries its own pair's label at near-ceiling and injects a conflicting signal.
- **G3 window flip about 0.3-0.7%.** Patching the true counterfactual activations at the four window positions does not move the decision, while patching o1 through the ` }` (the span) moves it fully (F = 1.0). So the decision depends on hook-9 activations **outside the window**. The screen does not separate whether those come from the openers (read by attention in blocks 9-11) or from the ` }` position's own hook-9 state; a post hoc, exploratory split is run separately. This is the pre-written "informative" outcome: steering the window positions at hook 9 cannot change this decision.
- **G1 (a new observation, not in the rule's predictions).** The model has a strong bias toward `)` after `}`: it is right on condition B (`[ ( {`, correct `)`) 96-100% of the time and wrong on condition A (`( [ {`, correct `]`) 75-85% of the time. It does read the opener order, weakly, on top of that bias. Take the mean log-odds of `)` over `]`: in A it is +0.70, +1.05, +1.06 and in B +3.20, +2.82, +1.55 (d = 0, 8, 24). The order shifts the decision by about 2.5, 1.8 and 0.5 nats. The effect decays with distance, and the prior toward `)` outweighs it in condition A.

## What this means for the direction
- Track A as written (supervised steering across four window positions on the delimiter-order task) is **closed for this task**: three independent reasons, each sufficient.
- A different behavior would need a new frozen rule and the same gates. The gates now say what to look for: a task where (1) the model reliably performs the behavior, (2) no single position decodes it at AUROC >= 0.97, and (3) patching the window positions at hook 9 moves the decision.
- Gate 3 is the more important lesson for the project. At hook 9 only three blocks remain downstream, and the decision position can re-read earlier tokens by attention, so intervening at hook 9 on non-final positions may be weak for many tasks. Steering at an earlier hook, or on the final position, are alternatives; neither is tested.
- Nothing here changes the Stage 1 result or the headroom spec.

## Post hoc, exploratory: which activations carry the decision (not part of rule v2; dev pairs 0..399; `explore_patch_result.json`)
Flip fraction `F = sum(L - L_patch) / sum(L + Lq)` when patching the partner's hook-9 activations at different positions of p:

| patched positions | d = 0 | d = 8 | d = 24 |
|---|---|---|---|
| window f1..f4 (rule's G3) | 0.0035 | 0.0030 | 0.0070 |
| the ` }` position only | 1.43 | 1.60 | 3.91 |
| o1..o3 (the three openers) | -0.43 | -0.61 | -2.98 |
| o1, o2 (the two swapped openers) | -0.49 | -0.67 | -3.14 |
| span o1..` }` (rule's harness check) | 1.0 | 1.0 | 1.0 |

- Patching only the ` }` position's hook-9 state moves the decision at least as far as the partner's own run (F > 1). The decision is carried by the final position's own state, which layers 0-8 have already computed from the openers.
- Patching the opener positions moves the decision slightly in the wrong direction (F < 0). I have no explanation for the sign; it is not read as a finding.
- At d = 24 the denominator `sum(L + Lq)` is small (the order effect is only about 0.5 nats), so F there is unstable; the d = 0 and d = 8 values are the ones to look at.
- Consequence for the direction, stated cautiously: at hook 9 the order information relevant to this decision is not routed through intermediate positions; intervening on non-final positions does nothing, and intervening on the final position works but is not a multi-position intervention.
