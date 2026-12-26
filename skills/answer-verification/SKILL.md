---
name: answer-verification
description: Use before submitting a final answer or when a candidate answer appears. Verifies each clue independently against cited evidence, checks spelling and answer type, and catches contradictions before the answer is committed.
---

# Answer Verification

A plausible candidate is not a verified answer.  Verification is a separate
pass with a different goal: try to falsify the candidate.

## Procedure

1. **Restate the answer type.** Is the question asking for a full name, a
   title, a number, a place, or a date?  A correct fact of the wrong type is
   still wrong (for example, a surname where a full name is requested).
2. **Build an evidence table.** One row per clue:
   ```
   clue | candidate fact | doc_id | exact quotation | verdict
   ```
   Every `supported` row needs a quotation from an opened document, not just
   a search snippet.
3. **Attack each row.** For each clue, search for a contradiction:
   `"<candidate>" <opposite fact>`, or check the document that would contain
   the competing value if one exists.  If no document contradicts it and one
   supports it, accept the row.
4. **Check identity, not just similarity.** Confirm that the document is
   about the same entity (same birth year, same employer), not a namesake.
5. **Check derived facts.** Recompute ages, date ranges, and "same year"
   claims.  Off-by-one errors are common.
6. **Resolve conflicts.** If two documents disagree, prefer the primary or
   institutional source, and record the conflict.  Do not average facts.
7. **Normalise the final string.** Use the canonical full name as written in
   the strongest source.  Remove explanation and citation markers from the
   answer field; put the evidence in `submit_answer`'s evidence list.
8. **Only then submit.** If any clue is unresolved, either run one targeted
   search or state the uncertainty in the reasoning while still submitting
   the best-supported answer.

See `references/verification-rubric.md` for the scoring rubric used by the
checker.
