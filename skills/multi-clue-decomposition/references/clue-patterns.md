# Clue pattern catalogue

| Surface form | Predicate to verify | Useful query shape |
|---|---|---|
| born in a stated decade | birth_year within the decade | `"<name>" born <decade>` |
| born under a zodiac sign | birth date within the sign's range | `<name> birthday` |
| discovered a molecule ... | discovery attributed to candidate | `<molecule> discovered by` |
| bachelor's then PhD at the same institute | two degrees, same institution | `"<institute>" "<name>" PhD` |
| participated in a competition in the same year | event year equals graduation year | `"<name>" "<event>" <year>` |
| military service outside the birthplace country | service country != birthplace | `"<name>" army` |
| shares a name with a well-known person | namesake ambiguity | `"<name>" <profession>` |
| accused of anti-competitive conduct | business/legal history | `"<name>" antitrust` |
| sentenced after a stated age | sentence year - birth year >= threshold | `"<name>" sentenced` |
| a stated transaction amount | amount paid or received | `"<name>" "<amount>" stake` |
| the only / first / last | superlative requires comparison | `first <role> <place>` |
| not X / except X | negative constraint | candidate + exclusion term |
| same year / same city / same school | equality between two events | both event names + candidate |

## Turning a clue into a query

1. Keep proper nouns and numbers; drop generic verbs.
2. If the clue is a relationship, search both endpoints and the relation word.
3. If the clue is numerical, search the number with its unit and a nearby noun.
4. If a candidate is known, search `"<candidate>" <clue keywords>` to verify,
   not to discover.
