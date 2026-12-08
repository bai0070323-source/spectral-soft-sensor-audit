# Official Data Access

The reproducibility workflow uses ten `.xlsb` workbooks from a publicly available industrial basic oxygen furnace (BOF) dataset. The original online data source provides the source materials under its own terms. The Git source tree does not store these workbooks, and the software repository's MIT license does not apply to them.

If you already have the separate workbook ZIP, check its SHA-256 against the accompanying checksum file, then extract it at the repository root. The archive places the workbooks under `data/Data/`. No GitHub Release download is assumed.

Place the ten files together in a dedicated directory, preserving these exact names:

- `Attachment 1. Heat No. 6B03205.xlsb`
- `Attachment 2. Heat No. 6B03206.xlsb`
- `Attachment 3. Heat No. 6B03270.xlsb`
- `Attachment 4. Heat No. 6B03271.xlsb`
- `Attachment 5. Heat No. 6C02057.xlsb`
- `Attachment 6. Heat No. 6C02058.xlsb`
- `Attachment 7. Heat No. 6C02059.xlsb`
- `Attachment 8. Heat No. 6C02060.xlsb`
- `Attachment 9. Heat No. 6C02107.xlsb`
- `Attachment 10. Heat No. 6C02108.xlsb`

By default, commands look in `data/Data/`. Alternatively, set `BOF_DATA_DIR` to the absolute path of your data directory (PowerShell example):

```powershell
$env:BOF_DATA_DIR = 'D:\authorized-data\bof-problem-b'
python experiments/matched_optical_ridge.py
```

The packaged `results/reference_inputs.json` records the expected SHA-256 digest for each workbook. The refit scripts require exactly those ten `.xlsb` filenames and check all digests before loading. If a file is missing, renamed, or differs, inspect your authorized source copy; do not alter the manifest to bypass the check.
