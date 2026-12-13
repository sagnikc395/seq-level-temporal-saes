# What did the unmatched kernels learn? Diagnostic, fixed 2026-12-13 before the run. The motif verdict stands whatever this shows.

Motif data only, seeds 0,1,2, causal and non-causal Conv K=4 at M=10 (as before) and M=40 (4x parameters, reported only), 0.5 codes,
training as motif.py. GPU nondeterminism means coverage counts may differ a little from job 10784. Weights are saved.
Per kernel: each slot is "strong" if it has >= 10% of the kernel's energy and |cos| >= 0.7 with one planted direction (motif m, step s).
Strong slots are grouped by (m, slot - s); the group with the most energy gives the class:
exact (offset 0, 4 slots), partial (offset 0, 2-3 slots), shifted (offset != 0, >= 2 slots), single (one strong slot holding >= 70% of the
energy), mixed (not the above, strong slots in 2 or more different (motif, offset) groups), weak (everything else). Also: the number of kernels
with strong slots in 2 or more groups; FVE, codes per position and motif |cos| per run ("exact" here, each slot >= 0.7, is looser than
the flattened |cos| >= 0.99 of RESULT.md, counted separately as motifs_cos99; M=10 reruns are compared with job 10784); motifs with an exact kernel, duplicate exact kernels, motifs present only as shifted or partial kernels.
No pass mark: descriptive, to choose between "stuck in shifted copies" and "stuck in mixtures".
