# Data management

The full dataset is maintained outside GitHub in the approved shared Google Drive location and in the primary developer's local project storage.

Expected local folders:

- `raw/`: authorised original files; never commit to Git.
- `interim/`: temporary preparation outputs; never commit to Git.
- `processed/`: prepared training/evaluation data; never commit to Git.
- `synthetic/`: synthetic claim records. Generated bulk files stay out of Git; small, non-sensitive test fixtures may be stored under `tests/fixtures/`.

Record dataset name, source, version, permission status, licence, download date, checksums and preparation steps in `01_data_acquisition/`. Do not distribute CarDD until its permission and licence conditions have been confirmed.
