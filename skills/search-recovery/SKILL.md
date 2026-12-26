---
name: search-recovery
description: Use when a search returns no results, only irrelevant documents, or the same documents repeatedly while a clue remains unresolved. Diagnoses the failure and applies a bounded reformulation strategy instead of repeating the query.
---

# Search Recovery

A failed search is information.  Repeating the same query wastes tool calls
and context.  Diagnose *why* the query failed before rewriting it.

## Diagnosis

Ask which failure mode applies:

- **Too specific** -- every term is rare or invented by the question; zero or
  one hit.  Remove constraints and synonyms; search a distinctive subset.
- **Too broad** -- results are generic pages about the topic.  Add a proper
  noun, a number, a year, or a quoted phrase.
- **Wrong vocabulary** -- the corpus describes the fact with different words.
  Open one top document and borrow its terminology.
- **Wrong surface form** -- names are transliterated, abbreviated, or have
  diacritics.  Try surname only, initials, and a variant spelling.
- **Wrong method** -- lexical search misses paraphrases, or dense search
  misses exact identifiers.  Switch the retrieval method.

## Bounded reformulation ladder

Apply at most **two** rungs per unresolved clue, then move to another clue.

1. Drop 1-2 of the least discriminative terms; keep proper nouns and numbers.
2. Replace a phrase with its likely synonym or broader category.
3. Add a quoted exact phrase that a page would contain.
4. Switch retrieval method (`sparse` for exact names/numbers, `dense` or
   `instruction` for paraphrases).
5. Search a related entity that the clue mentions (institute, award, work)
   and inspect its pages for the target.
6. Use `find_in_document` on a promising page to confirm a term before
   discarding it.

## Rules

- Never issue the exact same query and method twice; if you need it, change
  one element.
- After two failed reformulations, record the clue as `unresolved` and work
  on a different clue.  New context often makes the old clue searchable.
- A zero-result search should be followed by a broader query, not a narrower
  one.
- Keep a one-line note per attempt: `query -> what failed -> next change`.

See `references/query-patterns.md` for concrete rewrites.
