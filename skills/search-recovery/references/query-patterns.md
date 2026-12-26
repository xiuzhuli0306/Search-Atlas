# Query rewrites that usually recover

| Failed query | Likely failure | Rewrite |
|---|---|---|
| `scientist friendly colleagues born early 1900s sign discovered molecule disease` | too specific / natural language | `"<candidate>" chemist` or `"discovered" "<molecule>" 1930s` |
| `Morgan Vale prize science` | too broad | `"Morgan Vale" <prize> <decade>` |
| `person who founded company and returned after prison` | wrong vocabulary | `founder returned to company after corruption charges` |
| `Qwen embedding model` | exact identifier | `"Qwen3-Embedding" 0.6B` |
| spelling with diacritics | surface form | surname only, then add initial |
| `the institute on another continent` | unsearchable phrase | replace with candidate-specific institute name |

## Method routing

- Exact name, title, award, code, or number -> `sparse`
- Paraphrased relation or concept -> `dense`
- Long multi-clue question -> `instruction` or `hybrid`
- One method returns the same five pages -> switch to another method
