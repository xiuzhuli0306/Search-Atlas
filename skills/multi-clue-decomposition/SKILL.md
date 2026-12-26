---
name: multi-clue-decomposition
description: Use when a question bundles several independent constraints (dates, roles, awards, places, relatives, records) and the answer must satisfy all of them at once. Decomposes the question into an explicit clue checklist and drives one focused search per clue.
---

# Multi-Clue Decomposition

BrowseComp-style questions are puzzles: several unrelated facts point to one
entity.  A single similarity search over the whole question usually retrieves
documents about only the most salient clue.  Treat the question as a set of
atomic constraints instead.

## Procedure

1. **Extract every clue.** Split the question into short, independently
   verifiable statements.  Include implicit clues (pronouns, "same year",
   "same institute", "not their country of origin") and convert them into
   explicit predicates.
2. **Write a clue checklist** in this exact compact form and keep it in your
   reasoning:
   ```
   C1: <subject> <predicate> <value>
   C2: ...
   ```
   Mark each clue `open`, `supported:<doc_id>`, or `contradicted:<doc_id>`.
3. **Rank clues by discriminative power.** Prefer rare combinations:
   - a distinctive full name, placename, award, or numeric identifier;
   - a relationship between two entities;
   - a negation or exclusion;
   - a date range combined with a role.
   Search the most discriminative clue first, not the opening phrase.
4. **Search one clue at a time.** Turn a clue into a short keyword query using
   its rarest nouns.  Do not paste the whole question into the search tool.
5. **Record evidence per clue.** When a document supports a clue, store its
   doc_id and a short quotation.  A document that merely mentions a keyword is
   not evidence.
6. **Resolve conflicts.** If two candidates satisfy different subsets, search
   the clue on which they disagree.  A candidate is only viable when every
   clue is supported and none is contradicted.
7. **Answer only when the checklist is closed.** If time or search budget runs
   out, answer with the candidate that satisfies the most independent clues,
   and say which clue remains uncertain.

## Query patterns

- Convert a stated birth decade into a year range such as `"born <decade>"`,
  or search a known birth year once a candidate appears.
- Convert "same year as their degree" into a candidate-specific check such as
  `"<name> <year> bachelor"` rather than a generic query.
- Use quoted phrases for titles, award names, and exact phrases that a page
  is likely to contain.
- Prefer two short queries over one long natural-language query.

## Stop conditions

Stop decomposing when every remaining clue can be checked against a named
candidate.  If a clue cannot be operationalised, rewrite it as a yes/no check
for a candidate and continue.  Read `references/clue-patterns.md` for a longer
catalogue of clue types.
