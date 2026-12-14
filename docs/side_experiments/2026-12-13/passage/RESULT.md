# Passage-source probe on pile-10k: no advantage shown

Rule: RULE.md. Exploratory. 400 documents per label, five labels. ROC-AUC, seeds 0 1 2 in every cell. No task is at the .98 ceiling for
BatchTopK, so all five are read. About 20 codes per token in every arm. A K=4 Conv code writes 4 entries, so both Conv arms write about 4 times as much.

**Frozen verdict: no advantage shown** for Conv-BatchTopK, for the 4x Conv against BatchTopK, and for Conv-T-SAE. "Ahead on passage probing"
needed at least 3 tasks.

## S=5 (primary)

| task | BatchTopK | Conv K=4 | T-SAE (ours) | Conv 4x (diagnostic) |
|---|---|---|---|---|
| Pile-CC | .748 .741 .802 | .776 .743 .753 | .758 .797 .765 | .717 .813 .848 |
| OpenWebText2 | .842 .854 .833 | .871 .890 .851 | .869 .856 .834 | .859 .867 .874 |
| PubMed Abstracts | .918 .971 .945 | .974 .999 .962 | .952 .997 .943 | .964 .940 .966 |
| StackExchange | .989 .938 .992 | .993 .966 .969 | .994 .986 .986 | .949 .997 .994 |
| Github | .962 .950 .935 | .943 .932 .942 | .936 .941 .937 | .926 .932 .935 |

## Differences at S=5

"Ahead" on a task needs a mean difference above +.01, a positive difference in every seed, and the corrected bootstrap p below .05.

| task | comparison | mean difference | per seed | ahead |
|---|---|---|---|---|
| Pile-CC | conv-bt | -0.006 | +0.029 +0.002 -0.049 | no |
| Pile-CC | big4-bt | +0.029 | -0.031 +0.072 +0.046 | no |
| Pile-CC | conv-tsae | -0.016 | +0.018 -0.054 -0.012 | no |
| OpenWebText2 | conv-bt | +0.028 | +0.029 +0.036 +0.019 | yes |
| OpenWebText2 | big4-bt | +0.023 | +0.017 +0.013 +0.041 | yes |
| OpenWebText2 | conv-tsae | +0.018 | +0.003 +0.034 +0.018 | yes |
| PubMed Abstracts | conv-bt | +0.034 | +0.056 +0.028 +0.018 | yes |
| PubMed Abstracts | big4-bt | +0.012 | +0.046 -0.031 +0.021 | no |
| PubMed Abstracts | conv-tsae | +0.015 | +0.023 +0.001 +0.020 | yes |
| StackExchange | conv-bt | +0.003 | +0.004 +0.028 -0.023 | no |
| StackExchange | big4-bt | +0.007 | -0.040 +0.059 +0.002 | no |
| StackExchange | conv-tsae | -0.013 | -0.000 -0.021 -0.017 | no |
| Github | conv-bt | -0.010 | -0.019 -0.018 +0.007 | no |
| Github | big4-bt | -0.018 | -0.036 -0.018 -0.001 | no |
| Github | conv-tsae | +0.001 | +0.006 -0.009 +0.005 | no |

- Conv-BatchTopK: ahead on OpenWebText2 and PubMed, level on StackExchange, below on average on Github (one seed above) and Pile-CC (seeds mixed).
- Conv-T-SAE: ahead on OpenWebText2 and PubMed, below on average on Pile-CC (one seed above) and StackExchange (all seeds at or below), level on Github.
- The 4x Conv is ahead of BatchTopK on OpenWebText2 only.
- The bootstrap resamples documents for the seed-averaged difference. It leaves out variation between dictionary seeds, which is much larger,
  so its p-values and intervals (in passage.json) are not the uncertainty of an arm. Read the per-seed column.
- The T-SAE here lacks the nested reconstruction of the published T-SAE.
- It is also not revival-matched: it is the existing default run (dead features revived at 10M, against 1M for BatchTopK and both Conv arms),
  with about two-thirds of its features live. So Conv ahead of T-SAE is not read as a Conv advantage (see RULE.md).

## S=1 (reported only)

| task | BatchTopK | Conv K=4 | T-SAE (ours) | Conv 4x (diagnostic) |
|---|---|---|---|---|
| Pile-CC | .699 .619 .723 | .661 .646 .609 | .659 .667 .677 | .661 .647 .694 |
| OpenWebText2 | .658 .658 .632 | .696 .739 .873 | .807 .661 .741 | .772 .681 .704 |
| PubMed Abstracts | .772 .760 .730 | .841 .825 .852 | .875 .934 .811 | .825 .848 .707 |
| StackExchange | .808 .765 .872 | .881 .787 .821 | .861 .773 .806 | .812 .814 .810 |
| Github | .928 .866 .929 | .912 .871 .885 | .766 .908 .913 | .858 .837 .906 |

## S=20 (reported only)

| task | BatchTopK | Conv K=4 | T-SAE (ours) | Conv 4x (diagnostic) |
|---|---|---|---|---|
| Pile-CC | .900 .884 .890 | .890 .902 .899 | .896 .886 .878 | .890 .895 .897 |
| OpenWebText2 | .906 .903 .894 | .897 .917 .916 | .906 .903 .892 | .919 .911 .919 |
| PubMed Abstracts | .999 .999 .998 | .998 .999 .997 | .998 .999 .999 | .999 .998 .999 |
| StackExchange | .999 .996 .999 | .994 .998 .997 | .999 .999 .999 | .999 .997 .993 |
| Github | .994 .981 .996 | .991 .995 .989 | .995 .996 .994 | .989 .990 .988 |
