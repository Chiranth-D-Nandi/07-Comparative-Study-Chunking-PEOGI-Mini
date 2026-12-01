# Validation record

- All 13 unit/integration tests passed, including recovery equivalence.
- All 37,800 query/protocol observations have unique keys and complete retrieval traces.
- Evidence and context metrics were recomputed from the original source text and saved retrieval offsets and match the CSV measurements.
- Every token-budget context respects its declared allowance under the shared `cl100k_base` tokenizer.
- All 19,800 observations from the interrupted run reproduce exactly across nine quality/context metrics after recovery.
- The run manifest records completion, dataset hash, source hash, model revisions, dependency versions and recovery provenance.

Commands used:

```powershell
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python tools/validate_run.py results/study-recovered
python tools/validate_recovery.py results/study-complete results/study-recovered
```

The original interrupted directory is retained locally for recovery verification but excluded from the handoff ZIP. Timing limitations are documented in FINDINGS.md. Numerical audits do not establish cross-domain generalization or generated-answer quality.
