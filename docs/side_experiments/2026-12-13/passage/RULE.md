# Passage-source probe. Rule fixed 2026-12-13, before any number of this run and before any probe20 or synthetic result.

**Why.** Mean-pooled sparse probing of passage labels is the only real-data win across several seeds for the temporal crosscoder
(Manning-Coe et al. 2026, about +0.015 AUC over a per-token SAE). Exploratory and post hoc. This is the last new family of tests.

**Data.** pile-10k, label `meta.pile_set_name`, one-vs-rest for Pile-CC, OpenWebText2, PubMed Abstracts, StackExchange, Github (the five
largest). Up to 400 documents per label with at least 64 tokens, first 256 tokens, same model, layer and normalisation as probe20.

**Codes.** Mean of each atom's code over positions >= 14. Dictionaries: BatchTopK k=20 1M, Conv K=4 k=20 1M, Conv K=4 M=16,384 k=20 1M
(big4, 4x parameters, diagnostic), T-SAE default (existing; its loss lacks the nested reconstruction, see RUNLOG). Seeds 0-2.

**Probe.** 5-fold cross-validation over documents (seed 0). On each training fold pick the S atoms with the largest class-mean difference,
then L2 logistic regression (C=1) on those. S=5 is primary; S=1 and 20 are reported only. Metric: held-out ROC-AUC, mean over folds.

**Reading (S=5).** A task with BatchTopK mean AUC above 0.98 is at ceiling: reported, not read. Comparisons per task: Conv-BatchTopK,
big4-BatchTopK, Conv-T-SAE. Paired document bootstrap (2000) of the seed-averaged difference, Benjamini-Hochberg over all read comparisons.
"Ahead on a task" = BH p < 0.05, difference above +0.01, and positive in all three seed pairs. "Ahead on passage probing" = ahead on at
least 3 read tasks. A win over T-SAE alone is attributed to revival or to our T-SAE, not to Conv. Otherwise "no advantage shown".

**Predicted** (guess): Conv is not ahead on passage probing.

**Added 2026-12-13, before any number.** If fewer than 3 tasks are read (the rest at ceiling), the verdict is "not decidable at ceiling".

**Fixed at code time, before any number.** Documents: seed-0 shuffle, first 400 per label. "Rest" = the other four labels. Features are
standardised with the training fold's mean and SD. Means are over a document's real positions (no padding). Bootstrap p is two-sided, as
in probe20. "Positive in all three seed pairs" pairs dictionaries by seed. big4 has its own "ahead" (diagnostic only); "ahead on passage
probing" refers to Conv-BatchTopK.
