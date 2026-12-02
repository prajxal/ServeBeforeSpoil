# Data License and Attribution

## FoodGo Test Dataset

The vendored CSV files in `backend/data/raw/`:
- `backend/data/raw/foodgo-orders.csv` (500 orders)
- `backend/data/raw/foodgo-volunteers.csv` (50 volunteers)

are redistributed from the **FoodGo Test Dataset** (supporting *Dynamic Management of Food Redistribution for 412 Food Rescue*):

- **Author:** Zachary B. Rubinstein (Carnegie Mellon University / Mobility21)
- **Publication Date:** May 6, 2020
- **DOI:** [10.5281/zenodo.3801643](https://doi.org/10.5281/zenodo.3801643)
- **Source Record:** [https://zenodo.org/records/3801643](https://zenodo.org/records/3801643)
- **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

### Terms Under CC BY 4.0

Redistribution and reuse of these dataset files are permitted under the **CC BY 4.0** license, provided that appropriate credit is given to the original creator, a link to the license is included, and any changes made are indicated.

- The raw CSV files in `backend/data/raw/` are unmodified copies of the original FoodGo dataset files, verified against SHA-256 checksums in `backend/data/raw/CHECKSUMS.txt`.
- Any derived values or simulated dispatch outputs produced by ServeBeforeSpoil (such as `urgency_score`, assignment scores, and KPIs) are computed at cleaning/runtime and are not part of the original FoodGo CSVs.
