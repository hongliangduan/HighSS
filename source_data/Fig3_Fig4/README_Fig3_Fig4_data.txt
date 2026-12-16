Fig3_Fig4_data_v2.zip is stored here as six parts, because GitHub limits the size of files uploaded through its web interface.

Files
  Fig3_Fig4_data_v2.zip.001 ... Fig3_Fig4_data_v2.zip.006
      Consecutive byte ranges of Fig3_Fig4_data_v2.zip (parts 001-005: 20 MiB each; part 006: 4.1 MiB).
  SHA256SUMS.txt
      SHA-256 of each part and of the rebuilt Fig3_Fig4_data_v2.zip.

Rebuild the archive (put all six parts in one folder)
  Linux / macOS:  cat Fig3_Fig4_data_v2.zip.00* > Fig3_Fig4_data_v2.zip
  Windows (cmd):  copy /b Fig3_Fig4_data_v2.zip.001+Fig3_Fig4_data_v2.zip.002+Fig3_Fig4_data_v2.zip.003+Fig3_Fig4_data_v2.zip.004+Fig3_Fig4_data_v2.zip.005+Fig3_Fig4_data_v2.zip.006 Fig3_Fig4_data_v2.zip
  Any system:     open Fig3_Fig4_data_v2.zip.001 with 7-Zip and extract.

Check the result
  sha256sum -c SHA256SUMS.txt        (macOS: shasum -a 256 -c SHA256SUMS.txt)
  unzip -t Fig3_Fig4_data_v2.zip

Contents
  The archive unpacks to Fig3_data/ and Fig4_data/.

  Fig3_data/    Figure 3 and the native-control figure
    AF3/, Boltz/          inputs and saved predictions (AlphaFold 3, Boltz-1, mon-FT, com-FT)
    PDB/                  reference structures of the 46 source peptides
    HighSS_Fig3_FigS1/    scripts, source tables (data/) and figures (outputs/)
    Fig3_FigS1_script.zip copy of HighSS_Fig3_FigS1/
  Fig4_data/    Figure 4 and Supplementary Figure S2
    Boltz-1/, mon-FT/, com-FT/   predicted structures of the 576 designs
    AF3_scores.xlsx       AlphaFold 3 scores of the designs
    Fig4/, FigS2/         scripts, source tables and figures
    Fig4_FigS2_script.zip copy of Fig4/ and FigS2/

  The Figure 3 sets are the 348 counterfactual cases from 46 source peptides (138 with a target protein,
  210 as monomers) and the 46 native controls (19 with a target, 27 monomers), as listed in Table S2a.
  The three native controls that were excluded, and the five counterfactual cases derived from them, are not included.
  The native-control figure is Supplementary Figure S1 of the Supporting Information; the scripts and
  output folders still call it Supplementary_Figure_S3.

Reproduce the figures from the saved predictions
  Needs python >= 3.8 with matplotlib, numpy, pandas, openpyxl, biopython and gemmi
  (Fig3_data/HighSS_Fig3_FigS1/requirements.txt lists the Figure 3 packages).

  Figure 3 and the native-control figure (from the archive's top folder):
    cd Fig3_data/HighSS_Fig3_FigS1
    python extract_source_data.py --root .. --output-dir data     recomputes the two source tables (data/*.csv)
    python run_all.py                                             redraws the figures into outputs/

  Figure 4 (from the archive's top folder):
    python Fig4_data/Fig4/fig4_plot.py Fig4_data Figure4          writes Figure4.png/.pdf/.svg and Figure4_source_data.xlsx
