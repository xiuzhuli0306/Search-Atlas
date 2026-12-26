---
name: entity-disambiguation
description: Use when the target may be confused with a namesake or when the question describes an entity by attributes instead of naming it. Builds a candidate matrix, finds discriminating attributes, and eliminates candidates with evidence.
---

# Entity Disambiguation

Many questions deliberately describe a person or organisation whose name is
shared with a famous entity.  The first search hit is often the famous
namesake, not the target.  Do not anchor on the first plausible name.

## Procedure

1. **State the answer type.** Person, company, place, molecule, event, or work.
   Reject candidates of the wrong type immediately.
2. **Enumerate 2-4 candidates.** Include the obvious namesake and any less
   famous entity that matches at least two clues.  If no candidate is named,
   derive candidates from the clues (role + place + era).
3. **Build a candidate matrix.** Rows are candidates; columns are the atomic
   clues from the question.  Mark `+`, `-`, or `?`.
4. **Find the discriminating clue.** Choose the clue on which candidates
   differ most, especially a rare combination (unusual name + employer +
   year).  Search that clue paired with each candidate name.
5. **Eliminate with evidence, not intuition.** A candidate is rejected only
   when a document contradicts a hard clue (wrong birth century, wrong
   country, wrong profession).  A missing fact is `?`, not `-`.
6. **Check the namesake trap.** If the famous namesake fails a clue, search
   the remaining attributes without the name to discover the real entity.
7. **Commit.** Answer with the candidate whose row has the most `+` and no
   `-`.  If two candidates tie, report the one supported by the rarer clue.

## Query patterns

- Search `"<candidate>" "<rare clue phrase>"` for each candidate.
- Search the clue without any candidate name to surface the unknown entity:
  `"<award>" "<city>" <year> chemist`.
- Add the answer type as a term (`actor`, `businessman`, `chemist`) to filter
  namesakes.
- Use `find_in_document` on an opened page to check a specific candidate name
  and a discriminating number before accepting it.

See `references/candidate-matrix.md` for a worked example.
