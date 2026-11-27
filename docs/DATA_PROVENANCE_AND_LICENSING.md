# Data Provenance and Licensing Report — Smog Net (Phase 2)

## 1. Air Quality Data (`data/city_day.csv`)
- **Granularity Clarification:** The air-quality input file `city_day.csv` contains **city-level daily aggregated pollutant concentrations** (PM$_{2.5}$, PM$_{10}$, NO, NO$_2$, NO$_x$, NH$_3$, CO, SO$_2$, O$_3$, benzene, toluene, xylene, AQI, and AQI\_Bucket) across Indian cities from 2015-01-01 to 2020-07-01 (2,009 daily records for Delhi). It does **not** represent raw individual station-level sensor telemetry.
- **Original Data Origin:** Central Pollution Control Board (CPCB), Government of India continuous ambient air quality monitoring network.
- **Third-Party Compilation & Distribution:** Curated and compiled into CSV format by **Rohan Rao** and published on Kaggle as *Air Quality Data in India (2015–2020)* (`https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india`), and mirrored on GitHub at `https://github.com/adityarc19/aqi-india` (the download endpoint referenced in `data_loader.py`).
- **Verified License:** The Kaggle dataset catalogue specifies **CC0 1.0 Public Domain** (No Copyright). Previous Phase 1 manuscript text erroneously listed `CC-BY 4.0`; this has been corrected across the manuscript, bibliography, and repository documentation.

## 2. Meteorological Reanalysis Data (`data/nasa_power_delhi.csv`, `data/nasa_power_cities/*.csv`)
- **Product Nature:** All meteorological inputs (`T2M`, `T2M_MAX`, `T2M_MIN`, `RH2M`, `WS10M`, `WD10M`, `PRECTOTCORR`) are **MERRA-2 atmospheric reanalysis** products (`0.5° × 0.625°` latitude/longitude native grid resolution), not direct local weather-station observations.
- **Service & Endpoint:** NASA Langley Research Center Prediction of Worldwide Energy Resources (POWER) Project, Source Native Resolution Daily Data API (`https://power.larc.nasa.gov/api/temporal/daily/point`, Renewable Energy `RE` community).
- **Verified Retrieval Dates (from local retrieval records):**
  - Delhi (`28.6139°N, 77.2090°E`): retrieved **17 September 2026** (`2,009` daily rows, 0 missing).
  - Six transfer cities — Gurugram (`28.4595°N, 77.0266°E`), Lucknow (`26.8467°N, 80.9462°E`), Patna (`25.5941°N, 85.1376°E`), Hyderabad (`17.3850°N, 78.4867°E`), Bengaluru (`12.9716°N, 77.5946°E`), and Chennai (`13.0827°N, 80.2707°E`): retrieved **27 November 2026** (`2,009` daily rows each, 0 missing).
- **Reuse Terms:** NASA Earth Science data are openly available and redistributable with standard NASA POWER / MERRA-2 attribution (Gelaro et al., 2017; NASA Langley Research Center POWER Project).

## 3. Satellite Active-Fire Data (`data/firms_punjab_haryana_daily_2015_2020.csv`)
- **Product Nature:** MODIS Standard Processing (`MODIS_SP`, Collection 6/6.1 Terra and Aqua) active-fire detections retrieved via the NASA FIRMS Area API across Punjab and Haryana (`73.8–77.6°E, 27.5–32.5°N`) in 402 five-day intervals (`113,557` unique raw detections downloaded; `113,545` falling within `2015-01-01` to `2020-07-01`), aggregated by acquisition date into daily fire count and total Fire Radiative Power (FRP, MW).
- **Reuse Terms:** Open NASA LANCE / EOSDIS / FIRMS data with standard attribution (Giglio et al., 2016; NASA FIRMS / LANCE ESDIS). No API key (`FIRMS_MAP_KEY`) is stored in the repository.

## 4. Software Code
- **License:** MIT License (`LICENSE`).
- **Public Repository:** `https://github.com/hx010207/Smognet`.
