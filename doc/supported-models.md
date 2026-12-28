# Tested SentencePiece models

| Fixture | Format | Checks |
|---|---|---|
| EmbeddingGemma | Native BPE | Vocabulary, user-defined pieces and reference corpus |
| T5 spiece | Native Unigram | Unknown runs, IDs and source offsets |

The [CI workflow](../.github/workflows/ci.yml) pins the fixture sources.
See [Python comparison](python-compatibility.md) for hashes and cases.
These results apply to those bytes only. A model family can ship multiple
vocabulary formats. Inspect the [loader matrix](../README.md#compatibility-matrix)
before assuming a different checkpoint works.
