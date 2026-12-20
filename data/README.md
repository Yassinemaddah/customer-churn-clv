# Data

The data is not stored in this repository.

**Source:** Chen, D. (2019). *Online Retail II*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D (licence CC BY 4.0).
All transactions of a UK-based online gift wholesaler between 1 December 2009 and 9 December 2011 (1,067,371 rows).

`notebooks/01_data_collection.ipynb` downloads the zip file from UCI and converts the two Excel sheets into `online_retail_ii.parquet`. Each following notebook writes the files the next one needs:

| File | Written by | Used by |
|---|---|---|
| `online_retail_ii.parquet` | 01 | 02 |
| `sales_clean.csv`, `returns_clean.csv` | 02 | 03 – 07 |
| `churn_labels.csv` | 03 | 04 |
| `features.csv`, `model_data.csv` | 04 | 05, 06 |
| `churn_scores.csv` | 06 | 07, dashboard |
| `clv_scores.csv` | 07 | dashboard |

In Colab the files live in `MyDrive/`; locally, in this `data/` folder.
