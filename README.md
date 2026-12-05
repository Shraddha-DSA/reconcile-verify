# Solvendo Internship 2026 - submission

- `Problem-A/` - reconciler (standard library only, ~23 s for 50k x 50k on one core), `run.sh`, `matches.csv`, `claims.json`, `SETUP.md`, `NOTES.md`
- `Problem-B/` - `answers.json` (30 verdicts), `claims_check.json`, format checker

Run Problem A: `cd Problem-A && ./run.sh register_a.csv register_b.csv matches.csv`

Honest summary of what was measured
- Problem A: 5-fold cross-validated on the 2,500-row sample key: precision 0.985, recall 0.940, F1 0.962
  (an earlier simpler matcher with forced one-to-one assignment scored F1 0.70 on the same key).
  The hidden files may differ from this sample; see NOTES.md for limits.
- Problem B: verdicts rest on sources retrieved on 5 Dec 2026 (UN Treaty Collection, WTO, NATO). The expected score in
  `claims_check.json` is a model-based expectation, not a measured result.

Prompt history: see PROMPT_HISTORY_NOTE.txt - the full conversation must be exported from the chat interface and added.
