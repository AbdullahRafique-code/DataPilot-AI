# Evaluation datasets

From the project directory, run `python -m evaluation.datasets` to fetch and verify the three UCI releases. The default destination is `data/public`. Use `--data-dir` for another location or repeat `--dataset` to select specific releases. The command keeps a copy of each source ZIP and verifies both the archive and the extracted table with SHA-256. It copies only the listed members, preserving their bytes. Move any files the verifier identifies as mismatched before fetching again.

| Dataset | Use | Member in official ZIP | Data rows | Columns |
| --- | --- | --- | ---: | ---: |
| `bike` | Development | `day.csv` | 731 | 16 |
| `student` | Development | `student.zip` → `student-mat.csv` | 395 | 33 |
| `retail` | Held-out evaluation | `Online Retail.xlsx` | 541,909 | 8 |

The Bike Sharing evaluation uses the daily rental table. Student Performance uses the mathematics table. Each selected table is used in full, in published row order. The evaluation loads the files through the application importer with a comma for Bike Sharing, a semicolon for Student Performance, and the first worksheet for Online Retail. The loader retains duplicate and cancellation records and represents empty cells as missing.

## Sources and attribution

- Hadi Fanaee-T (2013), *Bike Sharing*, UCI Machine Learning Repository. [Dataset card](https://archive.ics.uci.edu/dataset/275/bike%2Bsharing%2Bdataset), [DOI](https://doi.org/10.24432/C5W894), [source ZIP](https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip).
- Paulo Cortez (2008), *Student Performance*, UCI Machine Learning Repository. [Dataset card](https://archive.ics.uci.edu/dataset/320/student%2Bperformance), [DOI](https://doi.org/10.24432/C5TG7T), [source ZIP](https://archive.ics.uci.edu/static/public/320/student%2Bperformance.zip).
- Daqing Chen (2015), *Online Retail*, UCI Machine Learning Repository. [Dataset card](https://archive.ics.uci.edu/dataset/352/online%2Bretail), [DOI](https://doi.org/10.24432/C5BW33), [source ZIP](https://archive.ics.uci.edu/static/public/352/online%2Bretail.zip).

UCI lists all three datasets under the Creative Commons Attribution 4.0 International license. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## SHA-256 checksums

These hashes identify the UCI downloads and table members verified on December 5, 2026.

| Local file | Bytes | SHA-256 |
| --- | ---: | --- |
| `bike.zip` | 279,992 | `b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401` |
| `day.csv` | 57,569 | `a6bcf826782d3c0fbfdcbeead17cd0884185a0dafe8ff10cd48a874ee7ba18be` |
| `student.zip` | 40,735 | `82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177` |
| `student-mat.csv` | 56,993 | `e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80` |
| `retail.zip` | 23,715,478 | `f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b` |
| `Online Retail.xlsx` | 23,715,344 | `43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d` |
