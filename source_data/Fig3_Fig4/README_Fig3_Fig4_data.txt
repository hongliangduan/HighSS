Fig3_Fig4_data.zip is stored here as six parts, because GitHub limits the size of files uploaded through its web interface.

Files
  Fig3_Fig4_data.zip.001 ... Fig3_Fig4_data.zip.006
      Consecutive byte ranges of Fig3_Fig4_data.zip (parts 001-005: 20 MiB each; part 006: 4.4 MiB).
  SHA256SUMS.txt
      SHA-256 of each part and of the rebuilt Fig3_Fig4_data.zip.

Rebuild the archive (put all six parts in one folder)
  Linux / macOS:  cat Fig3_Fig4_data.zip.00* > Fig3_Fig4_data.zip
  Windows (cmd):  copy /b Fig3_Fig4_data.zip.001+Fig3_Fig4_data.zip.002+Fig3_Fig4_data.zip.003+Fig3_Fig4_data.zip.004+Fig3_Fig4_data.zip.005+Fig3_Fig4_data.zip.006 Fig3_Fig4_data.zip
  Any system:     open Fig3_Fig4_data.zip.001 with 7-Zip and extract.

Check the result
  sha256sum -c SHA256SUMS.txt        (macOS: shasum -a 256 -c SHA256SUMS.txt)
  unzip -t Fig3_Fig4_data.zip

Contents
  The archive unpacks to Fig3_data/ and Fig4_data/.
