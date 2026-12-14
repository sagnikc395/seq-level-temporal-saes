# Non-causal cross-entropy recovered is not comparable. Written 2026-12-13, before any held-out `revive20` value.

Non-causal K=4 has `pad_left` 1, `pad_right` 2, `dec_offset` 1: `x_hat[s]` depends on `z[s+1]`, which reads activations up to position s+3. Patched
into layer 9, position s therefore carries information about later tokens, **including the one being predicted**. So its cross-entropy recovered
(0.976-0.979 stored, against BatchTopK's 0.939) is leakage, not quality, and is marked invalid for comparison. Its FVE is an easier task (it sees
the future) and is descriptive only. The same applies to the earlier k=5 non-causal value (0.916 against about 0.85-0.86 causal).
