# Local data

Place the supplied synthetic CSV files in this directory:

```text
data/
├── train_users.csv
└── sessions.csv
```

Raw CSVs are intentionally ignored by Git. The reviewed artifact records these
input checksums:

- `train_users.csv`: `1d57dabe8b06534e51f86520ce6a66b6f67cce1704fb77a3fcfb596124858818`
- `sessions.csv`: `63d4a31cd7202468b120b6e88df4389f4e0bc0188a4ea683fcae50f7addc0f27`

The user loader requires the account, signup, affiliate, device, browser,
booking-date, and `country_destination` columns in the supplied file. The
session loader requires `user_id`, `action`, `action_type`, `action_detail`,
`device_type`, and `secs_elapsed`.

The production prediction time is account signup. The supplied session schema
has no event timestamp, so session rows cannot be filtered to a defensible
pre-booking snapshot and are excluded from serving features. They are used
only for EDA and post-hoc evaluation strata. A future session model must add
an event timestamp and enforce an explicit as-of cutoff.
