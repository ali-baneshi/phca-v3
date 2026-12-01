# Current decisions

Status: describes decisions governing `42364c3`; verified 2026-12-01.

- Default GridWorld control uses geometry; the learned selector is experimental.
- NumPy is the sole hard runtime dependency. The MLP is the supported predictor;
  the graph predictor has been quarantined.
- CLI runs use timing-independent resource checks and disclose that omission.
- Results count attempts and distinguish unsuccessful or incomplete attempts.
- Removed code and its exclusive tests are quarantined in `attic/`.

The [historical decision log](../attic/docs/DECISIONS.md) retains the original
D-number headings, including superseded decisions. Use the
[D-number index](DECISION_INDEX.md) to locate a particular entry. The historical
log is evidence of previous reasoning, not a source of current behavior.
