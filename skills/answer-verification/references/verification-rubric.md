# Verification rubric

Score each candidate from 0 to 2 on each dimension; reject anything below 8/10
unless the search budget is exhausted.

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| Answer type | wrong entity type | partially right | exact requested type |
| Name form | nickname / surname only | partial | canonical full name |
| Clue coverage | < half clues | most clues | every clue supported |
| Contradictions | one hard contradiction | ambiguous | none |
| Source quality | search snippet only | one opened page | two independent pages |
| Derived facts | arithmetic wrong | unchecked | recomputed and correct |

## Common failure modes

- Answering a namesake because the famous entity dominates search results.
- Returning a surname when the question asks for a full name.
- Treating a mention as evidence of a relationship.
- Forgetting a negative clue ("not their country of origin").
- Submitting before checking date arithmetic (age at sentencing, decade of birth).
- Including a citation or explanation inside the answer string.
