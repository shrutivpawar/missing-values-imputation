# [Day 2] Missing Values Imputation

Pipeline to audit missing data in dirty datasets, evaluate baseline vs. post-imputation standard deviation, and execute a combined forward-fill (`ffill`) and backward-fill (`bfill`) strategy.

## Setup & Run
1. `python -m venv .venv`
2. `.venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. `python impute_missing_values.py`

## Quick Usage Example
python
from impute_missing_values import create_dirty_dataset, apply_ffill_bfill
```
dirty_df = create_dirty_dataset()
   clean_df = apply_ffill_bfill(dirty_df)
   print(clean_df.isna().sum())
   ```