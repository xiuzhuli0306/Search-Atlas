# Candidate matrix example

Question sketch (illustrative, not from the benchmark): a scientist shares a
name with a well-known politician, earned a doctorate at a particular institute,
won a named prize in a stated decade, and is known for one discovery.

| Clue | Alex Rivera (scientist) | Politician namesake | Other candidate |
|---|---|---|---|
| shares name with a public figure | + | + | ? |
| doctorate at the named institute | + | - | ? |
| prize in the stated decade | + | - | ? |
| credited with the discovery | + | - | ? |
| born in the stated decade | + | ? | + |

Decision rule: require at least one document per `+`, and at least one
contradiction per `-`.  Never fill a row from memory; fill it from snippets or
opened documents, recording the doc_id beside the mark.
