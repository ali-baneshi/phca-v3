# Documentation map

Status: current documentation map; checked against the working tree on 2026-12-09.

For current behavior, use the implementation and tests, then the README,
architecture, limitations, demo and current decisions. The `audit/` documents
record dated investigations and must be checked against the current code.
The compact evidence in `audit/measurements/` is indexed by
`docs/MEASUREMENTS.md`; its source revision and conditions define its scope.
The prospective selector study is specified in
[PREREGISTRATION.md](PREREGISTRATION.md), with its findings and raw artifact
linked from [RESULTS.md](RESULTS.md).
Archived documents and results under `attic/` are historical and may be wrong,
superseded or unreproducible. See `attic/README.md` for the quarantine ledger.

Do not reuse a numerical claim without its producing command or artifact and the
software environment. Update the document that owns a fact in the same change
as the code or evidence it describes. Use a verification date and a known
baseline revision or source fingerprint; a commit cannot contain its own hash.
