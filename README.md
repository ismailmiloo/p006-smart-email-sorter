# P006 — Smart Email Sorter

Synthetic three-folder NB and abstention; dry-run only, not real mail accuracy.

## Run locally
Python 3.14.9 was the verification runtime; standard library only. No install or download is required. Commands start at this repository root.

```sh
python -B -m unittest test_sorter -v
python -B sorter.py --out outputs/demo
```

## Python API
```python
from sorter import train, plan, evaluate
```
Train on the fixture training split, then pass the returned model and a row/text to the API; the CLI demonstrates serialized model round-trip.

## Preserved acceptance
Method: Assign synthetic messages to folders without sending or moving real email. Metric: macro F1 and abstention coverage. Original tests and their numerical thresholds are unchanged; see SOURCE-PROVENANCE.json for the exact original criterion.

## Limits and privacy
Only the explicitly retained fictional fixture is included. Its holdout is already known: rerunning these software tests is not new blind evaluation, production accuracy, real-world fairness evidence or employment guidance. No real messages, employee records, accounts, private data, downloaded weights or network adapters are included. P006 returns dry-run plans only, never sends or moves mail. P008 uses only experience; fictional audit groups are audit-only and do not establish fairness.

## Portability and rights
All application dependencies are inside this repo or Python standard library.
Source provenance and the exact artifact allowlist are retained. The upstream README declares no license, so the standing house instrument is applied to this specifically selected pair by owner-delegated grant. Scope and per-file grants are in [docs/NOTICE.md](docs/NOTICE.md). Published as a public repository.

See [license scope and provenance](docs/NOTICE.md).
