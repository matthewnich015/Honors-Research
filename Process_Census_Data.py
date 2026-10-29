# SCOPE: takes raw census blocks and age data and calculates density and mean age for each census block

import math
import random
import pandas as pd
import geopandas as gpd
import numpy as np
import shapely
import pathlib
import itertools

# load data
censusBlocks = gpd.read_file("../Data/Census_2020_Block_Polygons/Census_2020_Block_Polygons.shp")
ageByBlock = pd.read_csv("../Data/DECENNIALDHC2020.P12_2026-10-28T135842/DECENNIALDHC2020.P12-Data.csv")

# remove extention from GEO_ID
ageByBlock = ageByBlock.iloc[3:]
ageByBlock["GEO_ID"] = ageByBlock["GEO_ID"].str.removeprefix("1000000US")

# join
blockData = censusBlocks.merge(ageByBlock, left_on="GEOID20", right_on="GEO_ID", how="inner")

# calculate population density (total population / (sqaure meters / 1000 = square km)
blockData["Population_Density"] = blockData["P12_001N"].astype(float) / (blockData["Shape_Area"] / 1000).astype(float)

# calculate mean age (using middle of category for age, i.e. 5-9=7, and 87 for 85+)
blockData["Mean_Age"] = ((2.5 * ((blockData["P12_003N"].astype(float) + blockData["P12_027N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (7 * ((blockData["P12_004N"].astype(float) + blockData["P12_028N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (12 * ((blockData["P12_005N"].astype(float) + blockData["P12_029N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (16 * ((blockData["P12_006N"].astype(float) + blockData["P12_030N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (18.5 * ((blockData["P12_007N"].astype(float) + blockData["P12_031N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (20 * ((blockData["P12_008N"].astype(float) + blockData["P12_032N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (21 * ((blockData["P12_009N"].astype(float) + blockData["P12_033N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (23 * ((blockData["P12_010N"].astype(float) + blockData["P12_034N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (27 * ((blockData["P12_011N"].astype(float) + blockData["P12_035N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (32 * ((blockData["P12_012N"].astype(float) + blockData["P12_036N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (37 * ((blockData["P12_013N"].astype(float) + blockData["P12_037N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (42 * ((blockData["P12_014N"].astype(float) + blockData["P12_038N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (47 * ((blockData["P12_015N"].astype(float) + blockData["P12_039N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (52 * ((blockData["P12_016N"].astype(float) + blockData["P12_040N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (57 * ((blockData["P12_017N"].astype(float) + blockData["P12_041N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (60.5 * ((blockData["P12_018N"].astype(float) + blockData["P12_042N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (63 * ((blockData["P12_019N"].astype(float) + blockData["P12_043N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (65.5 * ((blockData["P12_020N"].astype(float) + blockData["P12_044N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (68 * ((blockData["P12_021N"].astype(float) + blockData["P12_045N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (72 * ((blockData["P12_022N"].astype(float) + blockData["P12_046N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (77 * ((blockData["P12_023N"].astype(float) + blockData["P12_047N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (82 * ((blockData["P12_024N"].astype(float) + blockData["P12_048N"].astype(float)) / blockData["P12_001N"].astype(float))) +
                         (87 * ((blockData["P12_025N"].astype(float) + blockData["P12_049N"].astype(float)) / blockData["P12_001N"].astype(float))))

blockData.to_file("../Output/Census_Data.gpkg", driver="GPKG")