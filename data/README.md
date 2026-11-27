# Data Directory — Provenance, Retrieval Dates & Licensing

This directory contains the open-access datasets used to reproduce all Phase 2 strictly causal experiments in *Smog Net*.

| File | Description | Original Source & Attribution | License / Terms | Retrieval Date |
|---|---|---|---|---|
| `city_day.csv` | City-level daily air-quality aggregates (`2015-01-01` to `2020-07-01`, 26 Indian cities; 2,009 Delhi rows) | Compiled from CPCB (Government of India) records; curated by Rohan Rao on Kaggle (*Air Quality Data in India (2015–2020)*, `https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india`), mirrored at `https://github.com/adityarc19/aqi-india` | **CC0 1.0 Public Domain** (per Kaggle dataset catalogue) | Cached from public mirror |
| `nasa_power_delhi.csv` | Daily MERRA-2 reanalysis (`0.5° × 0.625°` native resolution; `T2M`, `T2M_MAX`, `T2M_MIN`, `RH2M`, `WS10M`, `WD10M`, `PRECTOTCORR`) at `28.6139°N, 77.2090°E` | NASA Langley Research Center POWER Project (`https://power.larc.nasa.gov/`, Renewable Energy `RE` community daily point API) | Open NASA public data (attribution required) | `2026-09-17` |
| `nasa_power_cities/nasa_power_*.csv` | Daily MERRA-2 reanalysis (`2015-01-01` to `2020-07-01`, 2,009 days, 0 missing) for Gurugram, Lucknow, Patna, Hyderabad, Bengaluru, and Chennai | NASA Langley Research Center POWER Project (`https://power.larc.nasa.gov/`, `RE` community daily point API) | Open NASA public data (attribution required) | `2026-11-27` |
| `firms_punjab_haryana_daily_2015_2020.csv` | Daily aggregated MODIS Standard Processing (`MODIS_SP`, Terra & Aqua) fire counts and FRP (MW) over Punjab–Haryana (`73.8–77.6°E, 27.5–32.5°N`; 113,545 detections in 2015-01-01..2020-07-01) | NASA FIRMS / LANCE ESDIS (`https://firms.modaps.eosdis.nasa.gov/`) | Open NASA public data (attribution required) | Aggregated via `fetch_firms_data.py` |

*Note: Raw 5-day NASA FIRMS API chunks (`data/firms_raw_chunks/`) are excluded from Git tracking via `.gitignore` and can be re-fetched using a free user `FIRMS_MAP_KEY` environment variable.*
