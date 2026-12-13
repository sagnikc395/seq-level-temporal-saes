# Dated log for the structural probing test (kept by the assistant as the work happened)

- 2026-12-12 18:17 structural probing rule and script frozen after advisor review, before any SAE probe was fitted and before any #15 value was read: RULE.md 7ba5bd5adc050e74c715158beddb9d2db2c2689aa7fc4c1aeda3a361f3ac3dd1, probe_conv.py 822d0afa83e96b4f15aad5e20440eda42f37dd504e498132745aa034791474ab, probe.sbatch b125f8da76fd64d43b4b2d2a6d7addb7cd8d886d689d833927e6d2a33cc0cf17.
- 2026-12-12 18:17 structural probing submitted: COOK job 10592.
- 2026-12-12 19:00 structural probing (job 10592, 40 min) read in the frozen order: gate 1 dataset hash ok; gate 2 raw probes reproduce Stage 1 exactly (both AUROCs, chosen C); gate 3 all eight FVE > 0.6; then the six verdicts (C1 below A1 and B4 at every k and seed pair, all intervals exclude zero); then the order control (descriptive). No #15 value had been read.
