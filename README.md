# Reproducibility companion for the CACE draft

Repository: <https://github.com/bai0070323-source/spectral-soft-sensor-audit>. The package includes scripts, protocols, per-group errors and aggregates; it does not include third-party source measurements, a cache, or row-level predictions. Run commands from this repository root. The tested Python version is 3.14 with the pinned requirements.

## Regenerate manuscript evidence without raw data

Run `python -m pip install -r requirements.txt`, then `python jpc_research/manuscript_cace/make_cace_figures.py`. This generates the table fragments and vector artwork from the archived results. Work in a copy if regenerating: SHA256SUMS records the delivered files before any local changes. PDF byte hashes may differ after regeneration because of timestamps.

## Refit from authorized source data (optional)

- Obtain the ten third-party BOF workbooks through an authorized source. No stable access URL is currently supplied. Preserve names and place files under `data/Data/`. Verify the files against the [BOF input manifest](data/bof/BOF_INPUT_MANIFEST.json). First run `python scripts/audit_raw_oxygen_balance.py`, then run the Step 2–4 scripts under `jpc_research/experiments` in order: `direction_a_step2.py`, `direction_a_step3_split_audit.py`, `direction_a_step3_traps.py`, `direction_a_step4_spec_curve.py`, `direction_a_step4_simulate.py`.
- Download IndPenSim V3 from [Mendeley Data](https://doi.org/10.17632/pdnjz7zz5x.1); unpack under `data/indpensim/extracted/` preserving `Mendeley_data/`. Check the ZIP and extracted file digests against the [download manifest](data/indpensim/DOWNLOAD_MANIFEST.json). Run the Step 5 `_audit.py`, `_prep.py`, `_gate.py`, and `_audits.py` scripts in that order. The reader repairs the header in memory; do not edit the downloaded data. Formal runs can take an hour or more.

In `jpc_research/manuscript_cace`, compile with `pdflatex -output-directory=build manuscript_cace.tex`, `bibtex build/manuscript_cace`, then repeat `pdflatex` twice (create `build` first). The verification script supports checking the delivered manuscript from the parent author bundle, and checks its scientific inputs and tables separately in a standalone package.

## BOF input checksums

| Filename | Bytes | SHA-256 |
|---|---:|---|
| Attachment 1. Heat No. 6B03205.xlsb | 12633846 | `8c73aaefadb9c8d8c3f83b193d9b4583dcfdfb239446c69b7eacd4120820783c` |
| Attachment 2. Heat No. 6B03206.xlsb | 11426829 | `6a0558bcf4d02316e805fd566d441a21ff14f8c151d09dffc5a786608cf84c46` |
| Attachment 3. Heat No. 6B03270.xlsb | 12203551 | `f8e48e3dfa90b6b4031746781913e85cfe07c7ad5c69c049f027163a141b9a54` |
| Attachment 4. Heat No. 6B03271.xlsb | 12282213 | `ecf62c1c46a0ef94a6151d86f66e7c44b2a6005337c7d84735debcffed7a619a` |
| Attachment 5. Heat No. 6C02057.xlsb | 6916786 | `f8b4e18a408a61bf1fed4303f9554ae1d4aec0a643da076cc1ddffe89a1a5d59` |
| Attachment 6. Heat No. 6C02058.xlsb | 11683960 | `06da7f31ab390489a3efecd0b9047c4851ebfee12a09e86a284ba59fb178940e` |
| Attachment 7. Heat No. 6C02059.xlsb | 13807095 | `c86b2a668c62e3089249e4e1b9ffd284351919c2a244c11ef86ed89ed5febba5` |
| Attachment 8. Heat No. 6C02060.xlsb | 12224247 | `f135704ec92aa9418ae3d8c03b7c31ef4af27976b35fabf8430c5a8cdbfd0072` |
| Attachment 9. Heat No. 6C02107.xlsb | 12944390 | `30e817ac542c4ca852730c9c39ea72eea39199c7750acdb24fd5d8e9305cfb56` |
| Attachment 10. Heat No. 6C02108.xlsb | 13021834 | `06d915ba1c186da76b60a110bddf51b9a52944f623ad9e55eef02bc40cd4d90e` |


## License

The authors' analysis code, scripts, and reproduction tools in this repository are released under the [MIT License](LICENSE); the nested helper subtree under `jpc_research/manuscript_ist/reproducibility_ist/` retains its original MIT license notice. This license does not apply to the manuscript text or figures, nor to third-party industrial BOF workbooks or the IndPenSim V3 dataset, which remain subject to their respective original terms.
