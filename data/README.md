# Historical source data

Source: [sowide/bankruptcy_dataset](https://github.com/sowide/bankruptcy_dataset), maintained by the dataset authors. The exact revision, artifact sizes, and SHA-256 digests are recorded in [source_manifest.json](source_manifest.json). `python -m historical fetch` verifies cached and downloaded files against that manifest. Files are stored in the ignored `data/raw/` directory.

The source is distributed under [CC BY 4.0](LICENSE.source.md). Credit the authors and retain the source reference when distributing derived data or outputs. SignalForge's normalization, profiling, database loading, and model preprocessing are downstream transformations; the downloaded source files are retained unchanged.

Primary citation: Lombardo, G., Pellegrino, M., Adosoglou, G., Cagnoni, S., Pardalos, P. M., and Poggi, A. (2022). *Machine Learning for Bankruptcy Prediction in the American Stock Market: Dataset and Benchmarks*. Future Internet, 14(8), 244. [DOI](https://doi.org/10.3390/fi14080244).

The authors also request citation of Pellegrino et al. (2024), *A Multi-Head LSTM Architecture for Bankruptcy Prediction with Time Series Accounting Data*, Future Internet, 16(3), 79. See the [authors' citation request](https://github.com/sowide/bankruptcy_dataset#readme).

## Two distinct artifacts

| Artifact | Observed contents | Use in SignalForge |
|---|---|---|
| `american_bankruptcy_dataset.csv` | 78,682 observations, 8,971 anonymous company keys, fiscal years 1999–2018, 18 financial variables | Annual financial storage, data-quality audit, and descriptive SQL/EDA |
| Financial CSVs inside `dataset_paper.zip` | 6,190 distinct anonymous sample/company keys; 54 financial values across three source window positions | Chronological, company-disjoint baseline training and evaluation |

The raw annual CSV labels every year of a given company with the same `alive` or `failed` status. Its 5,220 failed-labeled company-year rows are **not** 5,220 independently dated bankruptcy events. There are 609 failed-labeled company keys in that artifact. No next-year target or filing date is inferred from these labels.

The released benchmark contains 3,142 training samples from 2001–2014, 233 validation samples from 2015, and 2,815 test samples from 2016–2018. Company keys do not overlap across those partitions. These actual artifact contents differ from the count and split dates described in the 2022 paper and repository prose. SignalForge reports the observed contents instead of silently assuming the published counts.

The benchmark outcome labels are retained as supplied. The source documentation describes bankruptcy prediction, but the supplied artifacts do not let us independently verify individual filing dates, exact prediction horizons, publication-time availability of accounting facts, or currency scaling. The baseline therefore evaluates prediction of the released sample labels.

The benchmark's field called `cik` contains anonymous strings such as `C1`. These are not treated as verified SEC identifiers and are not matched to the annual CSV's `C_1` or to Yahoo Finance companies.

The annual CSV has identical `X14` and `X17` values throughout, despite the paper assigning different variable names. That issue is preserved and flagged in the quality report. The baseline uses the separate named-feature benchmark, not those annual columns. The published variable-name mapping is retained in [data_dictionary.json](data_dictionary.json), with this qualification.
