# Data licences

The code in this repository is released under the MIT licence (see `LICENSE`).
The sample data and the model weights are distributed separately. The dashboard data in `app/data/`
are part of this repository but are not covered by the MIT licence. The licences below apply to them.
This file supersedes the copy inside the sample archive.

| Data | Source | Licence |
|---|---|---|
| Model weights (`terramoisture_v1.pt`) | this work | CC BY 4.0 |
| Dashboard predictions and metrics (`app/data/`) | this work | CC BY 4.0 |
| Twente in-situ soil moisture (sample data, dashboard) | DANS, doi:10.17026/dans-znj-wyg5 | CC BY 4.0 |
| Raam in-situ soil moisture (sample data, dashboard) | 4TU.ResearchData, doi:10.4121/uuid:276a8c0e-c9a9-4fdf-916a-75cfe06fa974, doi:10.4121/uuid:afb36ac8-e266-4968-8f76-0d1f6988e23d and the 2018-2019 release | CC0 |
| Sentinel-2 L2A imagery and derived inputs | Contains modified Copernicus Sentinel data 2017-2018, via Microsoft Planetary Computer | Copernicus Sentinel data terms (free and open) |
| Sentinel-1 RTC imagery and derived inputs | Contains modified Copernicus Sentinel data 2017-2018, RTC processed by Catalyst, via Microsoft Planetary Computer | CC BY 4.0 |
| ERA5-Land derived inputs | Generated using Copernicus Climate Change Service information 2016-2025. Muñoz Sabater (2019), doi:10.24381/cds.e2161bac, and ERA5 (Hersbach et al., 2023, doi:10.24381/cds.adbb2d47) where the ERA5-Land cell is ocean-masked | CC BY 4.0 |
| TerraMind embeddings | computed with TerraMind 1.0 base (IBM, ESA; https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base). Jakubik et al. (2025), TerraMind: Large-Scale Generative Multimodality for Earth Observation, ICCV 2025, 7383-7394, https://doi.org/10.1109/ICCV51701.2025.00693 | Apache 2.0 (model); embeddings CC BY 4.0 |
| Sentinel-2 cloud masks (`s2/cloud_mask`) | computed with SEnSeIv2-SegFormerB2-alldata-ambiguous (Francis, 2024, IEEE TGRS 62, doi:10.1109/TGRS.2024.3391625); the model itself (GPL-3.0) is not included | CC BY 4.0 (masks) |
| TROPOMI SIF derived inputs (`sif`) | TROPOSIF L2B, S5P-PAL collection L2B_SIF___ (NOVELTIS, UPV, SRON, LSCE, ESA); Guanter et al. (2021), Earth System Science Data, 13, 5423-5440, https://doi.org/10.5194/essd-13-5423-2021; contains modified Copernicus Sentinel data | CC BY-NC 4.0 (non-commercial use only; commercial use needs written permission from NOVELTIS) |
| GRACE/GRACE-FO terrestrial water storage derived inputs | JPL GRACE/GRACE-FO mascon CRI RL06.3Mv04 (Wiese et al., 2023, doi:10.5067/TEMSC-3JC634), via Google Earth Engine; supported by the NASA MEaSUREs Program | NASA open data |
| Soil property patches (`soil`) | OpenLandMap-soildb 30 m layers (bulk density, clay, sand, silt, pH, soil organic carbon content and density), OpenGeoHub. Hengl et al. (2026), Earth System Science Data, 18, 989-1036, https://doi.org/10.5194/essd-18-989-2026; data https://doi.org/10.5281/zenodo.15470431 | CC BY 4.0 |
| Digital elevation model (`dem`, resampled to 10 m) | Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. Accessed via Microsoft Planetary Computer (cop-dem-glo-30) | Licence for the use of the Copernicus WorldDEM-30 (free and open) |
| Land cover | Impact Observatory, Microsoft and Esri, 10 m annual land use/land cover v02 (io-lulc-annual-v02), via Microsoft Planetary Computer | CC BY 4.0 |
| Station list (`terramoisture/csvs/station_splits.csv`) | station names, coordinates, periods and site metadata from ISMN (Dorigo et al., 2021, Hydrology and Earth System Sciences, 25, 5749-5804, https://doi.org/10.5194/hess-25-5749-2021), ICOS (https://www.icos-cp.eu) and AmeriFlux (https://ameriflux.lbl.gov); split columns from this work | CC BY 4.0 (this work); cite the sources |

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30. Its use here implies no endorsement by the European Union, ESA or the data providers. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

When using the Twente or Raam data, cite the dataset DOIs above and the network descriptions:

- van der Velde, R., et al. (2023). Twente soil moisture and soil temperature monitoring network. Earth System Science Data, 15, 1889-1910. https://doi.org/10.5194/essd-15-1889-2023
- Benninga, H.-J. F., et al. (2018). The Raam regional soil moisture monitoring network in the Netherlands. Earth System Science Data, 10, 61-79. https://doi.org/10.5194/essd-10-61-2018

The in-situ observations used for training come from the International Soil Moisture Network (ISMN),
ICOS and AmeriFlux. They are not redistributed here; obtain them from https://ismn.earth,
https://www.icos-cp.eu and https://ameriflux.lbl.gov under their own terms.
