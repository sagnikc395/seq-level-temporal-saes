# XAI4Who 2027 short paper

Target the direct workshop submission. Use January 4 as the milestone for
choosing and freezing the follow-up experiment. The organizers list
April 25, 2027 at 23:59 AoE as the planned deadline and four pages as the
planned short format. Confirm those details and the archival policy when
the formal call appears. [Organizer announcement](https://www.aclweb.org/portal/content/xai4who-audience-aware-explainability-language-technologies-acl-2027)

## Follow-up experiment

Test how reliably a developer can use a few SAE features as evidence that a
delimiter remains open. Use fresh documents and the existing 500M-token
checkpoints. Freeze the feature selection, document splits and evaluation
before reading the new test scores.

- Give each SAE the same evidence budget. Show up to three feature
  contributions ranked by absolute magnitude, keeping their signs, and a
  fixed number of labeled high-activation
  examples from the fit split per feature. Give the BatchTopK and Conv-SAE
  probes the same four hidden states as input and report their distinct
  candidate and active code counts.
- On the fresh minimal pairs, test whether those short explanations preserve
  the full probe's decision and distinguish open from closed state. Use the
  probe's intercept plus the displayed contributions as the reduced score.
  Freeze the decision threshold on the selection split. Report agreement
  with the full probe and accuracy against the known labels separately.
- If developers can participate, give each reviewer the same evidence format
  with the architecture labels hidden. Ask them to infer delimiter state
  from the display and record accuracy and decision time. With no developer
  study, report the automated outcomes as evidence quality and reserve
  claims about usefulness for future work.

Also score held-out reconstruction using the same checkpoints if a separate
activation cache is available. Keep the original reconstruction comparison
and delimiter probe in the draft as context for the new test.
