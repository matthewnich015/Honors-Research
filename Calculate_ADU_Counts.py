# SCOPE: runs the calculations to determine the amount of ADUs allowed for each combination of variables

import os
import math
import random
import pandas as pd
import geopandas as gpd
import numpy as np
import shapely
import pathlib
import itertools
import rasterio
from concurrent.futures import ProcessPoolExecutor

# === GLOBAL VARIABLES =================================================================================================
# full area data paths (38,683 parcels)]
pF, bF = "../Data/Parcel_Polygons/REA_Property_Polygons.shp", "../Data/Building_Polygons/Building_Polygons.shp"
sF, zF = "../Data/Street_Network/Street_Network.shp", "../Data/Zoning_Polygons/Zoning_Polygons.shp"
fF, dF = "../Data/FEMA_Flood_Zone_Polygons/FEMA_Flood_Zone_Polygons.shp", "../Data/Driveway_Polygons/Driveway_Polygons.shp"
hF, tF = "../Data/Zoning_Historic_District_Polygons/Zoning_Historic_District_Polygons.shp", "../Data/Tree_Canopy/Tree_Canopy_2023.shp"
# large test data paths (4,159 parcels)
pL, bL = "../Data/Parcel_Polygons_Large/Parcel_Polygons_Large.shp", "../Data/Building_Polygons_Large/Building_Polygons_Large.shp"
sL, zL = "../Data/Street_Network_Large/Street_Network_Large.shp", "../Data/Zoning_Polygons_Large/Zoning_Polygons_Large.shp"
fL, dL = "../Data/FEMA_Flood_Zone_Polygons_Large/FEMA_Flood_Zone_Polygons_Large.shp", "../Data/Driveway_Polygons_Large/Driveway_Polygons_Large.shp"
hL, tL = "../Data/Zoning_Historic_District_Polygons_Large/Zoning_Historic_District_Polygons_Large.shp", "../Data/Tree_Canopy/Tree_Canopy_2023.shp"
# small test area data paths (339 parcels)
pS, bS = "../Data/Parcel_Polygons_Small/Parcel_Polygons_Small.shp", "../Data/Building_Polygons_Small/Building_Polygons_Small.shp"
sS, zS = "../Data/Street_Network_Small/Street_Network_Small.shp", "../Data/Zoning_Polygons_Small/Zoning_Polygons_Small.shp"
fS, dS = "../Data/FEMA_Flood_Zone_Polygons_Small/FEMA_Flood_Zone_Polygons_Small.shp", "../Data/Driveway_Polygons_Small/Driveway_Polygons_Small.shp"
hS, tS = "../Data/Zoning_Historic_District_Polygons_Small/Zoning_Historic_District_Polygons_Small.shp", "../Data/Tree_Canopy/Tree_Canopy_2023.shp"
# master data paths (default full area, change to test cases via functions)
(parcelsPath, buildingFootprintsPath, streetNetworkPath, zoningPath, floodplainsPath,
 historicDistrictsPath, drivewaysPath, treeCanopyPath) = pF, bF, sF, zF, fF, hF, dF, tF

# === PRIVATE FUNCTIONS ================================================================================================
# set test cases
def SetDataPathsToLargeTest():
    global parcelsPath, buildingFootprintsPath, streetNetworkPath, zoningPath, floodplainsPath, historicDistrictsPath, drivewaysPath
    (parcelsPath, buildingFootprintsPath, streetNetworkPath, zoningPath, floodplainsPath,
     historicDistrictsPath, drivewaysPath, treeCanopyPath) = pL, bL, sL, zL, fL, hL, dL, tL

def SetDataPathsToSmallTest():
    global parcelsPath, buildingFootprintsPath, streetNetworkPath, zoningPath, floodplainsPath, historicDistrictsPath, drivewaysPath
    (parcelsPath, buildingFootprintsPath, streetNetworkPath, zoningPath, floodplainsPath,
     historicDistrictsPath, drivewaysPath, treeCanopyPath) = pS, bS, sS, zS, fS, hS, dS, tS


# step 1 functions
def CalculateSetbacks(fullParcel: gpd.GeoDataFrame, parcel: gpd.GeoDataFrame, setback: int):
    # do a negative buffer to get the new full parcel with setback
    shrunk = fullParcel.set_index("Parcel_ID").geometry.buffer(-setback)
    matched = gpd.GeoSeries(list(parcel["Parcel_ID"].map(shrunk)), index=parcel.index, crs=parcel.crs)
    parcelSetbacks = parcel.copy()
    parcelSetbacks["geometry"] = parcel.geometry.intersection(matched, align=False)
    return parcelSetbacks

def CalculateLotCoverage(fullParcel: gpd.GeoDataFrame, buildingArea: float):
    buildingFootprints = gpd.read_file("../Data/Building_Polygons/Building_Polygons.shp")

    # find the area of buildings in the parcel
    spatialIndex = buildingFootprints.sindex
    fullParcel["buildings"] = [buildingFootprints.iloc[spatialIndex.query(p, predicate="intersects")].
    intersection(p).union_all() for p in fullParcel.geometry]
    fullParcel["areaExisting"] = gpd.GeoSeries(fullParcel["buildings"]).area

    # calculate lot coverage
    fullParcel["totalArea"] = fullParcel["areaExisting"] + buildingArea
    fullParcel["lotCoverage"] = fullParcel["totalArea"] / fullParcel.geometry.area
    return fullParcel

def CalculateFAR(fullParcel: gpd.GeoDataFrame, buildingArea: float):
    buildingFootprints = gpd.read_file("../Data/Building_Polygons/Building_Polygons.shp")

    # find the area of buildings in the parcel
    spatialIndex = buildingFootprints.sindex
    fullParcel["buildings"] = [buildingFootprints.iloc[spatialIndex.query(p, predicate="intersects")].
    intersection(p).union_all() for p in fullParcel.geometry]
    fullParcel["areaExisting"] = gpd.GeoSeries(fullParcel["buildings"]).area

    # calculate FAR (using 2.5 as average number of floors for pre-existing buildings)
    fullParcel["totalArea"] = fullParcel["areaExisting"] * 2.5 + buildingArea
    fullParcel["FAR"] = fullParcel["totalArea"] / fullParcel.geometry.area
    return fullParcel


# ADU checks
# checks if an ADU can fit in a parcel. Can only check for one ADU, not multiple, and only checks for detatched
def ADUCheckBasic(buildableArea: shapely.Polygon, parking=False, frontRotation=0.0):
    shapely.prepare(buildableArea)

    if buildableArea < 190:
        return False

    # create 2 polygons to test if they fit (square case and long case, general approximation for all cases)
    ADU1 = shapely.Polygon([(0, 0), (13.79, 0), (13.79, 13.79), (0, 13.79)])
    ADU2 = shapely.Polygon([(0, 0), (7, 0), (7, 27.15), (0, 27.15)])
    parkingSpace = shapely.Polygon([(0, 0), (13, 0), (13, 20), (0, 20)])
    ADUSizes = [ADU1, ADU2]
    if parking:
        ADUSizes = [parkingSpace]
    # create parking space polygon

    # find bounding box, rotation transformation, axis of rotation (centroid), and radius in both directions
    bBox = buildableArea.minimum_rotated_rectangle
    x, y = bBox.exterior.coords.xy
    dx, dy = x[1] - x[0], y[1] - y[0]
    angle = math.degrees(math.atan2(dy, dx))
    origin = shapely.geometry.Point(bBox.centroid.x, bBox.centroid.y)
    radiusX = math.hypot(x[1] - x[0], y[1] - y[0]) / 2
    radiusY = math.hypot(x[2] - x[1], y[2] - y[1]) / 2

    # run optimization polygon containment method on both ADU sizes to see if they fit
    fits = False
    for ADU in ADUSizes:
        if fits:
            break
        # set defaults
        vars = {1: 0, 2: 0, 3: 90} # vars are: posX, posY, rot
        varsLast = vars.copy() # vars are: posX, posY, rot
        score = 0
        scoreLast = 0

        # try 10 times to get it inside the polygon by placing randomly, this will get most cases very quickly
        options = {}
        for i in range(0, 10):
            inBounds = False
            while not inBounds:
                # find a random point in the bounding box
                x = random.uniform(origin.x - radiusX, origin.x + radiusX)
                y = random.uniform(origin.y - radiusY, origin.y + radiusY)
                point = shapely.affinity.rotate(shapely.geometry.Point(x, y), angle, origin=origin)
                # check if the point is inside the buildable area, if it is mark inBounds True and continue
                if point.intersects(buildableArea):
                    inBounds = True
                    vars = {1: point.x, 2: point.y, 3: angle} if not parking else {1: point.x, 2: point.y, 3: frontRotation}

            ADUT = shapely.affinity.translate(ADU, xoff=vars[1], yoff=vars[2])
            ADUT = shapely.affinity.rotate(ADUT, vars[3])
            overlap = buildableArea.intersection(ADUT)
            score = overlap.area
            if score > 189.9:
                fits = True
                break
            options[str(i+1)] = (vars[1], vars[2], vars[3], score)

        # if that didn't work, assume it is a harder case and continue with the best 3 of 10
        if not fits:
            bestOptions = [options[str(1)], options[str(2)], options[str(3)]]
            for i in range(4, 11):
                worstIndex = bestOptions.index(min(bestOptions, key=lambda k: k[3]))
                if options[str(i)][3] > bestOptions[worstIndex][3]:
                    bestOptions[worstIndex] = options[str(i)]

            # for each of the best 3 of 10, run the optimization function
            for bestOption in bestOptions:
                if not fits:
                    # set defaults
                    vars[1], vars[2], vars[3], score = bestOption[0], bestOption[1], bestOption[2], bestOption[3]

                    varsShift = {1: 1, 2: 1, 3: 1}  # vars are: posXDir, posYDir, rotDir
                    currentVar = 1
                    iteration = 1

                    while score < 189.9:
                        varsLast = vars.copy()
                        scoreLast = score

                        # if parking, skip rotation
                        if parking and currentVar == 3:
                            currentVar = 1
                            continue

                        # shift variable
                        if currentVar == 3:
                            variableShift = varsShift[currentVar] * 30
                        else:
                            variableShift = varsShift[currentVar] * 30 * (1 - score / 190)
                        unshiftedVar = vars[currentVar]  # used to undo later if shift decreases score
                        vars[currentVar] += variableShift

                        # evaulate new score, if score is 190, mark as fits
                        ADUT = shapely.affinity.translate(ADU, xoff=vars[1], yoff=vars[2])
                        ADUT = shapely.affinity.rotate(ADUT, vars[3])
                        inside = shapely.contains(buildableArea, ADUT)
                        if inside:
                            overlap = 190
                        else:
                            overlap = shapely.area(shapely.intersection(buildableArea, ADUT))
                        score = overlap
                        if score > 189.9:
                            fits = True
                            break

                        # re-evaluate shift for next time based on results
                        if score - scoreLast > 0:
                            if vars[currentVar] - varsLast[currentVar] > 0:
                                varsShift[currentVar] = 1 # if the shift helped and was positive, stay positive
                            else:
                                varsShift[currentVar] = -1 # if the shift helped and was negative, stay negative
                        else:
                            if vars[currentVar] - varsLast[currentVar] > 0:
                                varsShift[currentVar] = -1 # if the shift didn't help and was positive, change to negative
                            else:
                                varsShift[currentVar] = 1 # if the shift didnt help and was negative, change to positive
                            # if the shift didn't help, undo translation change (reset variable)
                            vars[currentVar] = unshiftedVar

                        # if iteration equals 1000, assume a loop and exit
                        iteration += 1
                        if iteration == 1000:
                            break

                        # change currentVar
                        if currentVar < 3:
                            currentVar += 1
                        else:
                            currentVar = 1
    if fits:
        # buildableArea = buildableArea.difference(ADUT) # cut out for testing
        return True
    else:
        return False

# CUT FROM PROJECT, NOT WORKING
# checks if multiple ADUs can fit in a parcel and returns the number that can fit
def ADUCheckMulti(buildableArea: shapely.Polygon, numUnits):
    print("Checking new parcel")
    # check overall square feet, accounting for ADU number and minimum FSD
    if buildableArea.area < 225 * numUnits:
        return buildableArea
    shapely.prepare(buildableArea)

    # create 2 polygons to test if they fit (square case and long case, general approximation for all cases)
    ADU1 = shapely.Polygon([(0, 0), (13.79, 0), (13.79, 13.79), (0, 13.79)])
    ADU2 = shapely.Polygon([(0, 0), (7, 0), (7, 27.15), (0, 27.15)])

    # create list of combination of ADU types
    combinationList = [[ADU2] * numUnits for i in range(numUnits)]
    for i in range(0, numUnits):
        for j in range (0, numUnits):
            if j <= i:
                combinationList[i][j] = ADU1
    combinationList.append([ADU2] * numUnits)

    # find bounding box, rotation transformation, axis of rotation (centroid), and radius in both directions
    bBox = buildableArea.minimum_rotated_rectangle
    x, y = bBox.exterior.coords.xy
    dx, dy = x[1] - x[0], y[1] - y[0]
    angle = math.degrees(math.atan2(dy, dx))
    origin = shapely.geometry.Point(bBox.centroid.x, bBox.centroid.y)
    radiusX = math.hypot(x[1] - x[0], y[1] - y[0]) / 2
    radiusY = math.hypot(x[2] - x[1], y[2] - y[1]) / 2

    # run optimization polygon containment method on all ADU combinations to see if they fit
    fits = False
    combinationNum = 1
    for combination in combinationList:
        print("combination " + str(combinationNum))
        combinationNum += 1
        if fits:
            break
        # set defaults (vars are posX, posY, rot for each variable)
        vars = [None] * (numUnits * 3)

        # try 10 times to get them inside the polygon by placing randomly, this will get most cases very quickly
        options = {}
        for i in range(0, 10):
            # randomize variables
            for j in range(0, numUnits):
                inBounds = False
                while not inBounds:
                    # find a random point in the bounding box
                    x = random.uniform(origin.x - radiusX, origin.x + radiusX)
                    y = random.uniform(origin.y - radiusY, origin.y + radiusY)
                    point = shapely.affinity.rotate(shapely.geometry.Point(x, y), angle, origin=origin)
                    # check if the point is inside the buildable area, if it is mark inBounds True and continue
                    if point.intersects(buildableArea):
                        inBounds = True
                        vars[j * 3 + 0] = point.x
                        vars[j * 3 + 1] = point.y
                        vars[j * 3 + 2] = angle

            # construct array of translated ADUs
            ADUTs = []
            for j in range(0, numUnits):
                ADUT = shapely.affinity.translate(combination[j], xoff=vars[j * 3 + 0], yoff=vars[j * 3 + 1])
                ADUT = shapely.affinity.rotate(ADUT, vars[j * 3 + 2])
                ADUTs.append(ADUT)
            ADUArray = np.array(ADUTs, dtype=object)

            # find the scores and penalties
            scores = shapely.area(shapely.intersection(ADUArray, buildableArea))
            arrayBuffered = shapely.buffer(ADUArray, 2.5)
            areas = shapely.area(shapely.intersection(arrayBuffered[:, None], arrayBuffered[None, :]))
            penaltyMatrix = np.triu(areas, k=1)
            penalties = (penaltyMatrix + penaltyMatrix.T).sum(axis=1)

            # evaluate scores and penalties
            if sum(scores) > 190 * numUnits - .1 and sum(penalties) / 2 < .1:
                fits = True
                break

            optionsList = []
            for j in range(0, numUnits):
                optionsList.extend(vars[j * 3 : j * 3 + 3])
            optionsList.extend(scores)
            optionsList.extend(penalties)
            options[str(i + 1)] = optionsList

        # if that didn't work, assume it is a harder case and continue with the best 3 of 10
        if not fits:
            bestOptions = [options[str(1)], options[str(2)], options[str(3)]]
            for i in range(4, 11):
                worstIndex = bestOptions.index(min(bestOptions, key=lambda k: sum(k[-2 * numUnits:-numUnits]) - sum(k[-numUnits:]) / 2))
                scoreCurrent = sum(options[str(i)][-2 * numUnits:-1 * numUnits])
                scoreBestWorst = sum(bestOptions[worstIndex][-2 * numUnits:-1 * numUnits])
                penaltyCurrent = sum(options[str(i)][-1 * numUnits:])
                penaltyBestWorse = sum(bestOptions[worstIndex][-1 * numUnits:])
                if scoreCurrent - penaltyCurrent / 2 > scoreBestWorst - penaltyBestWorse / 2:
                    bestOptions[worstIndex] = options[str(i)]

        # for each of the best 3 of 10, run the optimization function
        if fits:
            break
        for bestOption in bestOptions:
            if not fits:
                # set defaults
                vars = bestOption[:-2 * numUnits]
                scores = bestOption[-2 * numUnits:-1 * numUnits]
                penalties = bestOption[-1 * numUnits:]

                varsShift = [1] * (numUnits * 3) # vars are: posXDir, posYDir, rotDir for each unit
                currentVar = 0
                iteration = 1

                # create list of ADUTs, purpose is you only modify one at a time so its easier to store than recreate
                ADUTs = []
                for i in range(0, numUnits):
                    ADUT = shapely.affinity.translate(combination[i], xoff=vars[i * 3 + 0], yoff=vars[i * 3 + 1])
                    ADUT = shapely.affinity.rotate(ADUT, vars[i * 3 + 2])
                    ADUTs.append(ADUT)

                while sum(scores) < 190 * numUnits - .1 or sum(penalties) / 2 > .1:
                    # if the score is 190 and the penalty is 0, skip
                    if scores[currentVar // 3] > 189.9 and penalties[currentVar // 3] < .1:
                        currentVar = currentVar + 1 if currentVar < numUnits * 3 - 1 else 0
                        continue

                    #print(iteration)
                    #print(scores)
                    varsLast = vars.copy()
                    scoresLast = scores.copy()
                    penaltiesLast = penalties.copy()

                    # shift variable
                    if currentVar % 3 == 2:
                        variableShift = varsShift[currentVar] * 30
                    else:
                        variableShift = (varsShift[currentVar] * 5 *
                                         (1 - (scores[currentVar // 3] - penalties[currentVar // 3]) / 190)) + (varsShift[currentVar] * .1)
                    unshiftedVar = vars[currentVar] # used to undo later if shift decreases score
                    vars[currentVar] += variableShift

                    # translate corresponding ADU with the shift for currentVar, then convert to array
                    ADUIndex = currentVar // 3
                    if (currentVar % 3 == 0):
                        ADUT = shapely.affinity.translate(ADUTs[ADUIndex], xoff=variableShift)
                    elif (currentVar % 3 == 1):
                        ADUT = shapely.affinity.translate(ADUTs[ADUIndex], yoff=variableShift)
                    else:
                        ADUT = shapely.affinity.rotate(ADUTs[ADUIndex], variableShift)
                    oldADUT = ADUTs[ADUIndex] # used to undo later if shift decreases score
                    ADUTs[ADUIndex] = ADUT
                    ADUArray = np.array(ADUTs, dtype=object)

                    # find the score and penalty
                    scores[currentVar // 3] = shapely.area(shapely.intersection(ADUArray[currentVar // 3], buildableArea))
                    arrayBuffered = shapely.buffer(ADUArray, 2.5)
                    areas = shapely.area(shapely.intersection(arrayBuffered[:, None], arrayBuffered[None, :]))
                    penaltyMatrix = np.triu(areas, k=1)
                    penalties = (penaltyMatrix + penaltyMatrix.T).sum(axis=1)

                    # evaluate score and penalty
                    if sum(scores) > 190 * numUnits - .1 and sum(penalties) / 2 < .1:
                        fits = True
                        break

                    # re-evaluate shift for next time based on results
                    if (sum(scores) - sum(penalties) / 2) - (sum(scoresLast) - sum(penaltiesLast) / 2) > 0:
                        if vars[currentVar] - varsLast[currentVar] > 0:
                            varsShift[currentVar] = 1  # if the shift helped and was positive, stay positive
                        else:
                            varsShift[currentVar] = -1  # if the shift helped and was negative, stay negative
                    else:
                        #print("didn't help")
                        if vars[currentVar] - varsLast[currentVar] > 0:
                            varsShift[currentVar] = -1  # if the shift didn't help and was positive, change to negative
                        else:
                            varsShift[currentVar] = 1  # if the shift didnt help and was negative, change to positive
                        # if the shift didn't help, undo translation change (reset variable, ADUT, scores and penalties)
                        vars[currentVar] = unshiftedVar
                        ADUTs[ADUIndex] = oldADUT
                        scores = scoresLast
                        penalties = penaltiesLast

                    # if iteration equals 1000 * numUnits, assume a loop and exit
                    iteration += 1
                    if iteration == (1000 * numUnits):
                        break

                    # change currentVar
                    currentVar = currentVar + 1 if currentVar < numUnits * 3 - 1 else 0

    if fits:
        for ADUT in ADUTs:
            buildableArea = buildableArea.difference(ADUT) # cut out for testing
        return buildableArea
    else:
        print("failed")
        return buildableArea

# checks if multiple ADUs and parking can fit in a parcel and returns the number that can fit
def ADUCheckParking(buildableArea: shapely.Polygon, frontYardBuildable: shapely.Polygon, parcel: shapely.Polygon,
                    driveways: gpd.GeoDataFrame, streetNetwork: gpd.GeoDataFrame, atDet: int, ex: int):
    # find angle of front edge of parcel, the parking lot will be locked to this angle
    # find the bounding box polygon of the parcel and convert to edges
    bbox = parcel.minimum_rotated_rectangle
    coords = list(bbox.exterior.coords)
    edges = [shapely.LineString([coords[i], coords[i + 1]]) for i in range(len(coords) - 1)]
    bboxE = gpd.GeoDataFrame({"Edge_Type": None, "geometry": edges}, crs="EPSG:2283")

    # find the front of the bbox using the road centerline
    # create a buffer of the bbox and get only the road segments that intersect with that buffer
    buffer = bbox.buffer(100)
    nearbyStreets = gpd.clip(streetNetwork, buffer)
    # for each edge in the bbox
    fronts = gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:2283")
    if len(nearbyStreets) != 0:
        for idx, row in bboxE.iterrows():
            edge = row.geometry
            edgeCenter = edge.centroid
            # check if the edge is close enough to mark as front yard
            distance = min(edgeCenter.distance(nearbyStreets.geometry))
            if distance < 50:
                row = gpd.GeoDataFrame([{"geometry": bboxE.loc[idx, "geometry"]}], crs="EPSG:2283")
                fronts = pd.concat([fronts, row], ignore_index=True)
    # if there are more than one front edge or no front edges, use the driveway to determine the correct front edge
    if len(fronts) != 1:
        fronts = fronts.iloc[0:0]
        clipped = gpd.clip(driveways, bbox)
        if len(clipped) > 0:
            driveway = shapely.union_all(clipped.geometry)
        else:
            driveway = None
        # if there is no driveway or nearby streets, choose an edge at random
        if driveway == None or len(nearbyStreets) == 0:
            row = gpd.GeoDataFrame([{"geometry": bboxE.loc[0, "geometry"]}], crs="EPSG:2283")
            fronts = pd.concat([fronts, row], ignore_index=True)
        else:
            # find the closest street to the driveway
            nearbyStreets["distance"] = nearbyStreets.geometry.distance(driveway)
            closestStreetSegment = nearbyStreets.loc[nearbyStreets["distance"].idxmin()]
            # find the edge closest to the closest street
            distIdx = (10000, 0)
            for idx, row in bboxE.iterrows():
                edgeCenter = row.geometry.centroid
                distance = edgeCenter.distance(closestStreetSegment.geometry)
                if distance < distIdx[0]:
                    distIdx = (distance, idx)
            row = gpd.GeoDataFrame([{"geometry": bboxE.loc[distIdx[1], "geometry"]}], crs="EPSG:2283")
            fronts = pd.concat([fronts, row], ignore_index=True)
    front = fronts.loc[0, "geometry"]
    # find the angle of the front edge
    (x0, y0), (x1, y1) = front.coords[0], front.coords[1]
    parkingRotation = math.degrees(math.atan2(y1 - y0, x1 - x0))

    # create 2 ADU polygons to test if they fit (square case and long case, general approximation for all cases)
    ADU1 = shapely.Polygon([(0, 0), (13.79, 0), (13.79, 13.79), (0, 13.79)])
    ADU2 = shapely.Polygon([(0, 0), (7, 0), (7, 27.15), (0, 27.15)])
    # create parking space polygon
    parkingSpace = shapely.Polygon([(0, 0), (13, 0), (13, 20), (0, 20)])

    # create list of combination of ADU types
    combinationList = [[ADU1, parkingSpace], [ADU2, parkingSpace]]

    # find bounding box, rotation transformation, axis of rotation (centroid), and radius in both directions
    bBox = buildableArea.minimum_rotated_rectangle
    x, y = bBox.exterior.coords.xy
    dx, dy = x[1] - x[0], y[1] - y[0]
    angle = math.degrees(math.atan2(dy, dx))
    origin = shapely.geometry.Point(bBox.centroid.x, bBox.centroid.y)
    radiusX = math.hypot(x[1] - x[0], y[1] - y[0]) / 2
    radiusY = math.hypot(x[2] - x[1], y[2] - y[1]) / 2

    # do the same for front yard buildable
    bBoxf = frontYardBuildable.minimum_rotated_rectangle
    xf, yf = bBoxf.exterior.coords.xy
    dxf, dyf = xf[1] - xf[0], yf[1] - yf[0]
    anglef = math.degrees(math.atan2(dyf, dxf))
    originf = shapely.geometry.Point(bBoxf.centroid.x, bBoxf.centroid.y)
    radiusXf = math.hypot(xf[1] - xf[0], yf[1] - yf[0]) / 2
    radiusYf = math.hypot(xf[2] - xf[1], yf[2] - yf[1]) / 2

    # find the score targets for each combination
    scoreTargets = [shapely.area(ADU1.buffer(5)) + 260, shapely.area(ADU2.buffer(5)) + 260]

    # 3 cases:
    # at/det = 1 and ex = 1: can have an ADU and parking or just parking
    # at/det = 1 and ex = 0: can have ADU and parking or nothing
    # ad/det = 0 and ex = 1: can have parking or nothing
    returnCode = 0 # default is pass
    if buildableArea.area < 190 or frontYardBuildable.area < 260:
        atDet = 0
    if atDet == 1:
        # preprocessing optimization
        shapely.prepare(buildableArea)
        shapely.prepare(frontYardBuildable)

        # run optimization polygon containment method on both ADU combinations to see if they fit
        fits = False
        for i in  range(0, len(combinationList)):
            if fits:
                break
            # set defaults (vars are posX, posY, rot for ADU and parking space, although parking space rotation is never changed)
            vars = [None] * 6
            vars[5] = parkingRotation

            # try 10 times to get them inside the polygon by placing randomly, this will get most cases very quickly
            options = {}
            for k in range(0, 10):
                # randomize variables
                for j in range(0, 2):
                    inBounds = False
                    while not inBounds:
                        # find a random point in the bounding box (buildable are for ADU, front yard buildable for parking)
                        if j == 0:
                            x = random.uniform(origin.x - radiusX, origin.x + radiusX)
                            y = random.uniform(origin.y - radiusY, origin.y + radiusY)
                            point = shapely.affinity.rotate(shapely.geometry.Point(x, y), angle, origin=origin)
                        elif j == 1:
                            x = random.uniform(originf.x - radiusXf, originf.x + radiusXf)
                            y = random.uniform(originf.y - radiusYf, originf.y + radiusYf)
                            point = shapely.affinity.rotate(shapely.geometry.Point(x, y), anglef, origin=originf)
                        # check if the point is inside the buildable area, if it is mark inBounds True and continue
                        if j == 0 and point.intersects(buildableArea):
                            inBounds = True
                            vars[0] = point.x
                            vars[1] = point.y
                            vars[2] = angle
                        # if checking for the parking space, it has to be in the front yard too and rotation isn't set
                        elif j == 1 and point.intersects(frontYardBuildable):
                            inBounds = True
                            vars[3] = point.x
                            vars[4] = point.y

                # construct array of translated ADU and parking space (remember the second one is parking)
                polyTs = []
                for j in range(0, 2):
                    polyT = shapely.affinity.translate(combinationList[i][j], xoff=vars[j * 3 + 0], yoff=vars[j * 3 + 1])
                    polyT = shapely.affinity.rotate(polyT, vars[j * 3 + 2])
                    polyTs.append(polyT)
                polyArray = np.array(polyTs, dtype=object)
                # create a copy of the array with FSD built in to the ADU, use this for score and the previous one for penalty
                polyArrayFSD = polyArray.copy()
                ADU = polyArrayFSD[0]
                ADU = ADU.buffer(5)
                polyArrayFSD[0] = ADU

                # find the scores and penalties
                scores = [shapely.area(shapely.intersection(polyArrayFSD[0], buildableArea)),
                          shapely.area(shapely.intersection(polyArrayFSD[1], frontYardBuildable))]
                penalty = shapely.area(shapely.intersection(polyArray[0], polyArray[1]))

                # evaluate scores and penalty
                if sum(scores) > scoreTargets[i] - .1 and penalty < .1:
                    fits = True
                    break

                # add results into list
                optionsList = []
                optionsList.extend(vars)
                optionsList.extend(scores)
                optionsList.append(penalty)
                options[str(k + 1)] = optionsList

            # if that didn't work, assume it is a harder case and continue with the best 3 of 10
            if not fits:
                bestOptions = [options[str(1)], options[str(2)], options[str(3)]]
                for j in range(4, 11):
                    worstIndex = bestOptions.index(min(bestOptions, key=lambda k: sum(k[-3:-1]) - k[-1]))
                    scoreCurrent = sum(options[str(j)][-3:-1])
                    scoreBestWorst = sum(bestOptions[worstIndex][-3:-1])
                    penaltyCurrent = options[str(j)][-1]
                    penaltyBestWorse = bestOptions[worstIndex][-1]
                    if scoreCurrent - penaltyCurrent > scoreBestWorst - penaltyBestWorse:
                        bestOptions[worstIndex] = options[str(j)]

            # for each of the best 3 of 10, run the optimization function
            if fits:
                break
            scoreMaxADU = combinationList[i][0].buffer(5).area
            for bestOption in bestOptions:
                if not fits:
                    # set defaults
                    vars = bestOption[:-3]
                    scores = bestOption[-3:-1]
                    penalty = bestOption[-1]

                    varsShift = [1] * 5 # vars are: posXDir, posYDir, rotDir for ADU and parking space (but no rotation for parking space)
                    currentVar = 0
                    iteration = 1

                    # create list of polys, purpose is you only modify one at a time so its easier to store than recreate
                    polyTs = []
                    for j in range(0, 2):
                        polyT = shapely.affinity.translate(combinationList[i][j], xoff=vars[j * 3 + 0], yoff=vars[j * 3 + 1])
                        polyT = shapely.affinity.rotate(polyT, vars[j * 3 + 2])
                        polyTs.append(polyT)

                    while sum(scores) < scoreTargets[i] - .05 or penalty > .1:
                        # if iteration equals 2000, assume a loop and exit
                        iteration += 1
                        if iteration == 2000:
                            break

                        # if the score is max and the penalty is 0, skip
                        skipADU = currentVar // 3 == 0 and scores[0] > scoreMaxADU - .01 and penalty < .1
                        skipPark = currentVar // 3 == 1 and scores[1] > 260 - .01 and penalty < .1
                        if skipADU or skipPark:
                            currentVar = currentVar + 1 if currentVar < 4 else 0
                            continue

                        varsLast = vars.copy()
                        scoresLast = scores.copy()
                        penaltyLast = penalty

                        # shift variable
                        if currentVar % 3 == 2:
                            variableShift = varsShift[currentVar] * 30
                        else:
                            maxScore = scoreMaxADU if currentVar // 3 == 0 else 260
                            variableShift = (varsShift[currentVar] * 5 *
                                             (1 - (scores[currentVar // 3] - penalty) / maxScore)) + (varsShift[currentVar] * .1)
                        unshiftedVar = vars[currentVar] # used to undo later if shift decreases score
                        vars[currentVar] += variableShift

                        # translate corresponding poly with the shift for currentVar, then convert to array
                        polyIndex = currentVar // 3
                        if (currentVar % 3 == 0):
                            polyT = shapely.affinity.translate(polyTs[polyIndex], xoff=variableShift)
                        elif (currentVar % 3 == 1):
                            polyT = shapely.affinity.translate(polyTs[polyIndex], yoff=variableShift)
                        else:
                            polyT = shapely.affinity.rotate(polyTs[polyIndex], variableShift)
                        oldpolyT = polyTs[polyIndex] # used to undo later if shift decreases score
                        polyTs[polyIndex] = polyT
                        polyArray = np.array(polyTs, dtype=object)
                        # create a copy of the array with FSD built in to the ADU, use this for score and the previous one for penalty
                        polyArrayFSD = polyArray.copy()
                        ADU = polyArrayFSD[0]
                        ADU = ADU.buffer(5)
                        polyArrayFSD[0] = ADU

                        # find the scores and penalties
                        scores = [shapely.area(shapely.intersection(polyArrayFSD[0], buildableArea)),
                                  shapely.area(shapely.intersection(polyArrayFSD[1], frontYardBuildable))]
                        penalty = shapely.area(shapely.intersection(polyArray[0], polyArray[1]))

                        # evaluate scores and penalty
                        if sum(scores) > scoreTargets[i] - .1 and penalty < .1:
                            fits = True
                            break

                        # re-evaluate shift for next time based on results
                        if (sum(scores) - penalty) - (sum(scoresLast) - penaltyLast) > 0:
                            if vars[currentVar] - varsLast[currentVar] > 0:
                                varsShift[currentVar] = 1  # if the shift helped and was positive, stay positive
                            else:
                                varsShift[currentVar] = -1  # if the shift helped and was negative, stay negative
                        else:
                            #print("didn't help")
                            if vars[currentVar] - varsLast[currentVar] > 0:
                                varsShift[currentVar] = -1  # if the shift didn't help and was positive, change to negative
                            else:
                                varsShift[currentVar] = 1  # if the shift didnt help and was negative, change to positive
                            # if the shift didn't help, undo translation change (reset variable, ADUT, scores and penalties)
                            vars[currentVar] = unshiftedVar
                            polyTs[polyIndex] = oldpolyT
                            scores = scoresLast
                            penalty = penaltyLast

                        # change currentVar
                        currentVar = currentVar + 1 if currentVar < 4 else 0

        if fits:
            #for polyT in polyTs:
                #buildableArea = buildableArea.difference(polyT) # cut out for testing
            return returnCode # already returnCode = 0, best success, no further testing needed
        elif ex == 0:
            returnCode = 2 # fail in at/det and no ex to redeem with, no further testing needed
            return returnCode
    # at this point either at/det failed or ex only option, testing cases 1 and 3
    if frontYardBuildable.area < 260:
        ex = 0
    if ex == 1:
        # ADU and parking doesn't fit or not allowed. check if just parking fits
        if ADUCheckBasic(frontYardBuildable, True, parkingRotation):
            returnCode = 1
        else:
            returnCode = 2
    else:
        returnCode = 2
    return returnCode



# misc. other
# use this to seperate the front and back yard of a parcel
def SplitFrontBackYard(parcel: shapely.Polygon, driveways, buildingFootprints, streetNetwork):
    # find the bounding box polygon of the parcel and convert to edges
    bbox = parcel.minimum_rotated_rectangle
    coords = list(bbox.exterior.coords)
    edges = [shapely.LineString([coords[i], coords[i+1]]) for i in range(len(coords)-1)]
    bboxE = gpd.GeoDataFrame({"Edge_Type": None, "geometry": edges}, crs="EPSG:2283")

    # find the front of the bbox using the road centerline
    # create a buffer of the bbox and get only the road segments that intersect with that buffer
    buffer = bbox.buffer(100)
    nearbyStreets = gpd.clip(streetNetwork, buffer)
    # for each edge in the bbox
    fronts = gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:2283")
    if len(nearbyStreets) != 0:
        for idx, row in bboxE.iterrows():
            edge = row.geometry
            edgeCenter = edge.centroid
            # check if the edge is close enough to mark as front yard
            distance = min(edgeCenter.distance(nearbyStreets.geometry))
            if distance < 50:
                row = gpd.GeoDataFrame([{"geometry": bboxE.loc[idx, "geometry"]}], crs = "EPSG:2283")
                fronts = pd.concat([fronts, row], ignore_index=True)
    # if there are more than one front edge or no front edges, use the driveway to determine the correct front edge
    if len(fronts) != 1:
        fronts = fronts.iloc[0:0]
        clipped = gpd.clip(driveways, bbox)
        if len(clipped) > 0:
            driveway = shapely.union_all(clipped.geometry)
        else: driveway = None
        # if there is no driveway or nearby streets, choose an edge at random
        if driveway == None or len(nearbyStreets) == 0:
            row = gpd.GeoDataFrame([{"geometry": bboxE.loc[0, "geometry"]}], crs = "EPSG:2283")
            fronts = pd.concat([fronts, row], ignore_index=True)
        else:
            # find the closest street to the driveway
            nearbyStreets["distance"] = nearbyStreets.geometry.distance(driveway)
            closestStreetSegment = nearbyStreets.loc[nearbyStreets["distance"].idxmin()]
            # find the edge closest to the closest street
            distIdx = (10000, 0)
            for idx, row in bboxE.iterrows():
                edgeCenter = row.geometry.centroid
                distance = edgeCenter.distance(closestStreetSegment.geometry)
                if distance < distIdx[0]:
                    distIdx = (distance, idx)
            row = gpd.GeoDataFrame([{"geometry": bboxE.loc[distIdx[1], "geometry"]}], crs = "EPSG:2283")
            fronts = pd.concat([fronts, row], ignore_index=True)
    front = fronts.loc[0, "geometry"]

    # find all buildings in the parcel
    buildings = gpd.clip(buildingFootprints, bbox)
    # find the largest building (main house)
    if len(buildings) != 0:
        building = buildings.loc[buildings.geometry.area.idxmax()]
        # find the center point
        buildingCenter = building.geometry.centroid
    # if there are no buildings, the center point will be the parcel centroid
    else:
        buildingCenter = parcel.centroid

    # move the front edge to the center point
    coords = list(front.coords)
    offsetX = buildingCenter.x - coords[0][0]
    offsetY = buildingCenter.y - coords[0][1]
    yardSplit = shapely.affinity.translate(front, offsetX, offsetY)
    # expand the line in both directions
    coords = list(yardSplit.coords)
    direction = (coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
    newCoords = ([(coords[0][0] - direction[0], coords[0][1] - direction[1])] + coords +
                 [(coords[1][0] + direction[0], coords[1][1] + direction[1])])
    yardSplit = shapely.LineString(newCoords)

    # split the bounding box with the line
    split = shapely.ops.split(bbox, yardSplit)
    splitBox = list(split.geoms)
    # mark as front and back yard
    dist1 = splitBox[0].centroid.distance(front)
    dist2 = splitBox[1].centroid.distance(front)
    if dist1 < dist2:
        frontBox = splitBox[0]
        backBox = splitBox[1]
    else:
        frontBox = splitBox[1]
        backBox = splitBox[0]
    # use the split bounding box to split the parcel
    parcelGDF = gpd.GeoDataFrame(geometry=[parcel], crs = "EPSG:2283")
    frontYardGDF = gpd.clip(parcelGDF, frontBox)
    backYardGDF = gpd.clip(parcelGDF, backBox)
    return pd.Series({"Front_Yard": shapely.union_all(frontYardGDF.geometry), "Back_Yard": shapely.union_all(backYardGDF.geometry)})

# === STEP 0: SETUP & CHARACTERISTIC DATA ==============================================================================
def Step0():
    print("STEP 0: Loading data")
    # Projected Coordinate System: NAD 1983 StatePlane Virginia North FIPS 4501 (US Feet)
    # Projection: Lambert Conformal Conic
    # WKID: 2283
    parcels = gpd.read_file(parcelsPath)
    zoning = gpd.read_file(zoningPath)
    floodplains = gpd.read_file(floodplainsPath)
    historicDistricts = gpd.read_file(historicDistrictsPath)
    buildingFootprints = gpd.read_file(buildingFootprintsPath)
    driveways = gpd.read_file(drivewaysPath)
    streetNetwork = gpd.read_file(streetNetworkPath)

    print("STEP 0: Removing parcels in non-residential zones, floodplains, or historic districts")
    # remove all parcels that are not residential zoned or are in a floodplain or historic district
    nonResidentialMask = ~zoning["ZN_DESIG"].str.contains("R-6|R-5|R-8|R-10|R-20|R15-30T|R-10T|R2-7|RA-H-3.2")
    nonResidential = zoning[nonResidentialMask]

    floodplains = floodplains[floodplains.geometry.is_valid]
    mask = floodplains["FLD_ZONE"].str.contains("A")
    floodplains = floodplains[mask]

    merged = gpd.GeoDataFrame(pd.concat([floodplains, historicDistricts, nonResidential]))
    mask = parcels.geometry.apply(lambda g: merged.intersects(g).any())
    filteredParcels = parcels[~mask]

    # add a column to parcels giving each parcel an id
    filteredParcels = filteredParcels.reset_index(drop=True)
    filteredParcels["Parcel_ID"] = filteredParcels.index

    # remove all building footprints that aren't in remaining parcels
    print("STEP 0: Removing all building footprints that aren't in remaining parcels")
    buildingFootprints = buildingFootprints[buildingFootprints.geometry.is_valid]
    filteredFootprints = buildingFootprints.overlay(filteredParcels, how="intersection")

    # cut building footprint and driveways out of remaining parcels
    print("STEP 0: Removing building footprints and driveways from parcels")
    merged = gpd.GeoDataFrame(pd.concat([filteredFootprints, driveways]))
    parcelStart = filteredParcels.overlay(merged, how="difference")

    # add characteristic data
    print("STEP 0: Adding census and Walkscore data to parcels")
    # load data
    censusData = gpd.read_file("../Output/Census_Data.gpkg")
    walkScore = rasterio.open("../Data/Walk_Score.tif")
    bikeScore = rasterio.open("../Data/Bike_Score.tif")
    transitScore = rasterio.open("../Data/Transit_Score.tif")
    # spatial join for census data and Walkscore data
    parcelCentroids = gpd.GeoDataFrame(geometry=parcelStart.geometry.centroid, crs="EPSG:2283")
    sJoinCols = gpd.sjoin(parcelCentroids, censusData[["Population_Density", "Mean_Age", "geometry"]], how="left", predicate="within")
    coords = [(p.x, p.y)for p in parcelCentroids.geometry]
    with walkScore as src:
        sJoinCols["Walk_Score"] = [v[0] for v in src.sample(coords)]
    with bikeScore as src:
        sJoinCols["Bike_Score"] = [v[0] for v in src.sample(coords)]
    with transitScore as src:
        sJoinCols["Transit_Score"] = [v[0] for v in src.sample(coords)]
    parcelStart[["Population_Density", "Mean_Age", "Walk_Score", "Bike_Score", "Transit_Score"]] = (
        sJoinCols[["Population_Density", "Mean_Age", "Walk_Score", "Bike_Score", "Transit_Score"]])

    # split front and back yard
    print("STEP 0: Splitting front and back yard")
    splitYards = filteredParcels.geometry.apply(lambda g: SplitFrontBackYard(g, driveways, buildingFootprints, streetNetwork)).apply(pd.Series)
    frontYards = gpd.GeoDataFrame({"Parcel_ID": splitYards.index, "geometry": splitYards["Front_Yard"]}, crs="EPSG:2283")
    backYards = gpd.GeoDataFrame({"Parcel_ID": splitYards.index, "geometry": splitYards["Front_Yard"]}, crs="EPSG:2283")

    print("STEP 0: Saving results to file")
    filteredParcels.to_file("../Output/Full_Parcels.gpkg", layer="FullParcels")
    frontYards.to_file("../Output/Front_Yards.gpkg", layer="FrontYards")
    backYards.to_file("../Output/Back_Yards.gpkg", layer="BackYards")
    parcelStart.to_file("../Output/Step0_Parcels.gpkg", layer="ParcelStart")
    filteredFootprints.to_file("../Output/Step0_Building_Footprints.gpkg", layer="FilteredFootprints")


# === STEP 1: SETBACKS, LOT COVERAGE, AND FAR ==========================================================================
def Step1():
    print("STEP 1: Loading data")
    # Projected Coordinate System: NAD 1983 StatePlane Virginia North FIPS 4501 (US Feet)
    # Projection: Lambert Conformal Conic
    # WKID: 2283
    parcels = gpd.read_file("../Output/Step0_Parcels.gpkg", layer="ParcelStart")
    fullParcels = gpd.read_file("../Output/Full_Parcels.gpkg", layer="FullParcels")
    buildingFootprints = gpd.read_file("../Output/Step0_Building_Footprints.gpkg", layer="FilteredFootprints")

    setbacks = [5, 10, 20, 30]
    FARs = [.3, .5, .7, .9]
    lotCoverages = [.2, .4, .6, .8]

    # existing building ADUs
    print("STEP 1: Finding valid existing buildings")
    parcels["existing"] = 0
    for idx, parcel in fullParcels.geometry.items():
        buildings = buildingFootprints[buildingFootprints.intersects(parcel)].copy()
        # only keep buildings where >50% intersect the parcel
        percentIn = buildings.geometry.intersection(parcel).area / buildings.geometry.area
        buildings = buildings[percentIn > 0.5]

        if len(buildings) > 1:
            buildings["Area"] = buildings.geometry.area
            buildings = buildings.drop(buildings["Area"].idxmax())
            if buildings["Area"].between(190, 800).any():
                parcels.loc[idx, "existing"] = 1
    validParcels = parcels[parcels["existing"] == 1]
    validParcels = validParcels.drop(columns="existing")
    validParcels.to_file("../Output/Step1_ExistingBuildingParcels.gpkg", OVERWRITE="YES", layer="ExistingBuildingParcels")


    # Setbacks
    print("STEP 1: Calculating for setbacks")
    for setback in setbacks:
        print("STEP 1: Calculating Setback of " + str(setback) + " feet")
        parcelSetbacks = CalculateSetbacks(fullParcels, parcels, setback)
        result = parcelSetbacks.copy()
        result["Valid"] = parcelSetbacks.geometry.apply(ADUCheckBasic)
        mask = result["Valid"] == True
        result = result.loc[mask]
        result.to_file("../Output/S" + str(setback) + "/S" + str(setback) + ".gpkg", OVERWRITE="YES")

    fp = fullParcels[fullParcels["Parcel_ID"].isin(parcels["Parcel_ID"])].copy()

    # Lot Coverage
    print("STEP 1: Calculating for lot coverages")
    result = CalculateLotCoverage(fp, 190)
    for setback in setbacks:
        print("STEP 1: Calculating Lot Coverages for setback of " + str(setback) + " feet")
        base = gpd.read_file("../Output/S" + str(setback) + "/S" + str(setback) + ".gpkg")
        for lotCoverage in lotCoverages:
            result["Valid"] = result["lotCoverage"] < lotCoverage
            mask = result["Valid"] == True
            newResult = result.loc[mask]
            newResult = base.merge(newResult[["Parcel_ID"]], on="Parcel_ID")
            newResult.to_file("../Output/S" + str(setback) + "/L" + str(int(lotCoverage * 100)) +
                           "/S" + str(setback) + "L" + str(int(lotCoverage * 100)) + ".gpkg", OVERWRITE="YES")

    # FAR
    print("STEP 1: Calculating for FARs")
    result = CalculateFAR(fp, 190)
    for setback in setbacks:
        print("STEP 1: Calculating FARs for setback of " + str(setback) + " feet")
        base = gpd.read_file("../Output/S" + str(setback) + "/S" + str(setback) + ".gpkg")
        for FAR in FARs:
            result["Valid"] = result["FAR"] < FAR
            mask = result["Valid"] == True
            newResult = result.loc[mask]
            newResult = base.merge(newResult[["Parcel_ID"]], on="Parcel_ID")
            newResult.to_file("../Output/S" + str(setback) + "/F" + str(FAR).replace("0", "") +
                           "/S" + str(setback) + "F" + str(FAR).replace("0", "") + ".gpkg", OVERWRITE="YES")


# === STEP 2: HOUSING TYPE, TREE PRESERVATION, FRONT/BACK YARD, ADU TYPE, ADU NUMBER, PARKING ==========================

# prep for parellelization
# per worker globals, used for parking parellelization
G = {}

def initWorker(driveways, streetNetwork, step0Parcels, fullParcels, frontYards, treeCanopy, parkingOption):
    G["driveways"] = driveways
    G["streets"] = streetNetwork
    G["step0"] = step0Parcels
    G["full"] = fullParcels
    G["frontYards"] = frontYards
    G["canopy"] = treeCanopy
    G["parkingOption"] = parkingOption
    # computed once per worker, reused by every combo
    G["frontYardsUnion"] = frontYards.union_all()
    G["canopyUnion"] = treeCanopy.union_all()
    G["fullGeom"] = fullParcels.set_index("Parcel_ID").geometry

def runCombo(combo):
    setback, FARLC, housingType, treeOption, yardOption = combo
    path = f"../Output/{setback}/{FARLC}/{housingType}/{treeOption}/{yardOption}/"
    parcels = gpd.read_file(path + setback + FARLC + housingType + treeOption + yardOption + "temp1.gpkg")

    # prep parking buildable area
    PbuildableAreaAll = G["step0"].copy()
    if treeOption == "treePreservation":
        PbuildableAreaAll["geometry"] = PbuildableAreaAll.geometry.difference(G["canopyUnion"])
    PbuildableAreaAll["geometry"] = PbuildableAreaAll.geometry.intersection(G["frontYardsUnion"])
    frontGeom = PbuildableAreaAll.set_index("Parcel_ID").geometry

    for parking in G["parkingOption"]:
        pathlib.Path(path + parking).mkdir(parents=True, exist_ok=True)
        parcelsOut = parcels.copy()

        if len(parcelsOut) != 0 and parking == "parking":
            parcelsTemp = parcelsOut.copy()
            parcelsTemp["Full"] = parcelsTemp["Parcel_ID"].map(G["fullGeom"])
            parcelsTemp["Front"] = parcelsTemp["Parcel_ID"].map(frontGeom)
            parcelsTemp["AtDet"] = parcelsTemp[["Attached_Count", "Detached_Count"]].max(axis=1)
            parcelsTemp["Ex"] = parcelsTemp["Existing_Count"]

            parcelsOut = parcelsOut.loc[parcelsTemp.index].copy()
            parcelsOut["Return_Code"] = parcelsTemp.apply(
                lambda r: ADUCheckParking(r.geometry, r.Front, r.Full, G["driveways"], G["streets"], r.AtDet, r.Ex), axis=1)
            parcelsOut = parcelsOut[parcelsOut["Return_Code"] != 2].copy()
            parcelsOut.loc[parcelsOut["Return_Code"] == 1, ["Attached_Count", "Detached_Count"]] = 0
            parcelsOut = parcelsOut.drop(columns="Return_Code")

        # write to file
        parcelsOut.to_file(path + parking + "/" + setback + FARLC + housingType + treeOption + yardOption + parking + ".gpkg", OVERWRITE="YES")
    return

def runAllCombos(setbacks, FARLCs, housingTypes, treePreservation, frontBackYard, parkingOption, driveways, streetNetwork,
                 step0Parcels, fullParcels, frontYards, treeCanopy, workers=9):
    combos = list(itertools.product(setbacks, FARLCs, housingTypes, treePreservation, frontBackYard))
    with ProcessPoolExecutor(max_workers=workers,
                             initializer=initWorker,
                             initargs=(driveways, streetNetwork, step0Parcels, fullParcels, frontYards, treeCanopy, parkingOption)) as pool:
        for r in pool.map(runCombo, combos, chunksize=1):
            print(r)

def Step2():
    print("STEP 2: Loading data")
    # Projected Coordinate System: NAD 1983 StatePlane Virginia North FIPS 4501 (US Feet)
    # Projection: Lambert Conformal Conic
    # WKID: 2283
    fullParcels = gpd.read_file("../Output/Full_Parcels.gpkg", layer="FullParcels")
    frontYards = gpd.read_file("../Output/Front_Yards.gpkg", layer="FrontYards")
    zoning = gpd.read_file(zoningPath)
    treeCanopy = gpd.read_file(treeCanopyPath)
    buildingFootprints = gpd.read_file(buildingFootprintsPath)

    # lists of file path extensions
    setbacks = ["S5", "S10", "S20", "S30"]
    FARLCs = ["F.3", "F.5", "F.7", "F.9", "L20", "L40", "L60", "L80"]
    housingTypes = ["Single", "SingleMulti"]
    treePreservation = ["noTreePreservation", "treePreservation"]
    frontBackYard = ["backOnly", "frontAndBack"]
    parkingOption = ["noParking", "parking"]
    '''
    # housing type
    print ("STEP 2: Calculating for housing type")
    # split zoning for single family only
    singleMask = zoning["ZN_DESIG"].str.contains("R-6|R-5|R-8|R-10|R-20|R-10T")
    singleZoning = zoning[singleMask]
    for setback, FARLC in itertools.product(setbacks, FARLCs):
        path = ("../Output/" + setback + "/" + FARLC + "/")
        parcels = gpd.read_file(path + setback + FARLC + ".gpkg")
        for housingType in housingTypes:
            # create folder
            pathlib.Path(path + housingType).mkdir(parents=True, exist_ok=True)
            # if there are valid parcels and is single family, find single family only parcels
            if len(parcels.geometry) != 0 and housingType == "Single":
                mask = parcels.geometry.apply(lambda g: singleZoning.intersects(g).any())
                parcels = parcels[mask]
            # write to file
            parcels.to_file(path + housingType + "/" + setback + FARLC + housingType + ".gpkg", OVERWRITE="YES")

    # tree preservation
    print ("STEP 2: Calculating for tree preservation")
    for setback, FARLC, housingType in itertools.product(setbacks, FARLCs, housingTypes):
        path = ("../Output/" + setback + "/" + FARLC + "/" + housingType + "/")
        parcels = gpd.read_file(path + setback + FARLC + housingType + ".gpkg")
        for treeOption in treePreservation:
            # create folder
            pathlib.Path(path + treeOption).mkdir(parents=True, exist_ok=True)
            # if there are valid parcels and is tree preservation, remove tree canopy from buildable area and re-assess
            if len(parcels.geometry) != 0 and treeOption == "treePreservation":
                parcelsNoTrees = gpd.overlay(parcels, treeCanopy, how="difference")
                parcelsNoTrees["Valid"] = parcelsNoTrees.geometry.apply(ADUCheckBasic)
                mask = parcelsNoTrees["Valid"] == True
                parcels = parcelsNoTrees.loc[mask]
            # write to file
            parcels.to_file(path + treeOption + "/" + setback + FARLC + housingType + treeOption + ".gpkg", OVERWRITE="YES")

    # front / back yard
    print ("STEP 2: Calculating for back or front and back yard")
    for setback, FARLC, housingType, treeOption in itertools.product(setbacks, FARLCs, housingTypes, treePreservation):
        path = ("../Output/" + setback + "/" + FARLC + "/" + housingType + "/" + treeOption + "/")
        parcels = gpd.read_file(path + setback + FARLC + housingType + treeOption + ".gpkg")
        for yardOption in frontBackYard:
            # create folder
            pathlib.Path(path + yardOption).mkdir(parents=True, exist_ok=True)
            # if there are valid parcels and back yard only, remove front yard from buildable area and re-assess
            if len(parcels.geometry) != 0 and yardOption == "backOnly":
                parcelsBackyard = gpd.overlay(parcels, frontYards, how="difference")
                parcelsBackyard["Valid"] = parcelsBackyard.geometry.apply(ADUCheckBasic)
                mask = parcelsBackyard["Valid"] == True
                parcels = parcelsBackyard.loc[mask]
            # write to file
            parcels.to_file(path + yardOption + "/" + setback + FARLC + housingType + treeOption + yardOption + ".gpkg", OVERWRITE="YES")

    # ADU type
    print ("STEP 2: Calculating for ADUType")
    # prep FSD buildings and existing buildings
    buildings = buildingFootprints.geometry.buffer(5).union_all()
    existingBuildingParcels = gpd.read_file("../Output/Step1_ExistingBuildingParcels.gpkg")

    for setback, FARLC, housingType, treeOption, yardOption in itertools.product(
    setbacks, FARLCs, housingTypes, treePreservation, frontBackYard):
        path = ("../Output/" + setback + "/" + FARLC + "/" + housingType + "/" + treeOption + "/" + yardOption + "/")
        parcels = gpd.read_file(path + setback + FARLC + housingType + treeOption + yardOption + ".gpkg")
        # if there are valid parcels, reasses ADU fit for multiple types
        if len(parcels.geometry) != 0:
            # create columns (all are valid for attached)
            parcels[["Detached_Count", "Attached_Count", "Existing_Count"]] = 0, 1, 0

            # remove FSD (Fire seperation distance) buffer of main building from buildable area and reasses
            parcelsFSD = parcels.copy()
            parcelsFSD["geometry"] = parcels.geometry.difference(buildings)
            parcelsFSD["Valid"] = parcelsFSD.geometry.apply(ADUCheckBasic)

            # mark the ones where detatched does work as detached (in addition to attached)
            parcels.loc[parcelsFSD["Valid"], "Detached_Count"] = 1

        # mark parcels with valid exisiting buildings
        # if the parcel is valid for non-exisiting ADUs, mark the row
        if len(parcels) > 0:
            parcels.loc[parcels["Parcel_ID"].isin(existingBuildingParcels["Parcel_ID"]), "Existing_Count"] = 1
            parcelIDs = set(parcels["Parcel_ID"]) # store parcel IDs for easy check later
        else:
            parcelIDs = set()
        # if the parcel isn't valid for non-existing ADUs (not in parcels), add it to the dataframe
        missing = existingBuildingParcels[~existingBuildingParcels["Parcel_ID"].isin(parcelIDs)].copy()
        missing[["Detached_Count", "Attached_Count", "Existing_Count"]] = 0, 0, 1
        parcels = pd.concat([parcels, missing], ignore_index=True)

        # write to file
        parcels.to_file(path + setback + FARLC + housingType + treeOption + yardOption + "temp1.gpkg", OVERWRITE="YES")
    
    #
    # ADU number (CUT FROM PROJECT)
    print ("STEP 2: Calculating for ADUNumber")
    for setback, FARLC, housingType, treeOption, yardOption in itertools.product(
    setbacks, FARLCs, housingTypes, treePreservation, frontBackYard):
        path = ("../Output/" + setback + "/" + FARLC + "/" + housingType + "/" + treeOption + "/" + yardOption + "/")
        parcels = gpd.read_file(path + setback + FARLC + housingType + treeOption + yardOption + "temp1.gpkg")
        # if there are valid parcels, reasses ADU fit for multiple ADUs
        if len(parcels.geometry) != 0:
            # mark all attached and existing with 0 detached as excluded
            attached = parcels.loc[parcels["Attached_Count"] == 1, "Parcel_ID"]
            existingOnly = parcels.loc[(parcels["Existing_Count"] == 1) & (parcels["Detached_Count"] == 0), "Parcel_ID"]
            excluded = pd.concat([attached, existingOnly])

            # copy parcels and remove excluded for testing purposes, cut out FSD
            parcelsTemp = parcels[~parcels["Parcel_ID"].isin(excluded)]
            buildings = parcelsTemp.geometry.intersection(buildingFootprints.geometry)
            buildings = buildings.buffer(5)
            parcelsTemp["geometry"] = parcelsTemp.geometry.difference(buildings)

            # for two, three, four, add num detached, mark two for parcels where they fit
            for i in range(2, 5):
                parcelsTemp["Valid"] = parcelsTemp.apply(lambda r: ADUCheckMulti(r.geometry, i), axis=1)
                validIDs = parcelsTemp.loc[parcelsTemp["Valid"] == True, "Parcel_ID"]
                parcels.loc[parcels["Parcel_ID"].isin(validIDs), "Detached_Count"] = i

        # write to file
        parcels.to_file(path + parkingOption[0] + "/" + setback + FARLC + housingType + treeOption + yardOption + parkingOption[0] + ".gpkg", OVERWRITE="YES")
    '''

    # parking
    print ("STEP 2: Calculating for parking")
    # load data
    driveways = gpd.read_file(drivewaysPath)
    streetNetwork = gpd.read_file(streetNetworkPath)
    fullParcels = gpd.read_file("../Output/Full_Parcels.gpkg")
    frontYards = gpd.read_file("../Output/Front_Yards.gpkg")
    step0Parcels = gpd.read_file("../Output/Step0_Parcels.gpkg")

    runAllCombos(setbacks, FARLCs, housingTypes, treePreservation, frontBackYard, parkingOption, driveways, streetNetwork,
                 step0Parcels, fullParcels, frontYards, treeCanopy)

    ''' REPLACED WITH PARALLELIZED VERSION
    for setback, FARLC, housingType, treeOption, yardOption in itertools.product(
    setbacks, FARLCs, housingTypes, treePreservation, frontBackYard):
        path = ("../Output/" + setback + "/" + FARLC + "/" + housingType + "/" + treeOption + "/" + yardOption + "/")
        parcels = gpd.read_file(path + setback + FARLC + housingType + treeOption + yardOption + "temp1.gpkg")

        # prep parking buildable area
        PbuildableAreaAll = step0Parcels.copy()
        PbuildableAreaAllT = PbuildableAreaAll.copy()
        PbuildableAreaAllT["geometry"] = PbuildableAreaAll.geometry.difference(treeCanopy.union_all())
        PbuildableAreaAll["geometry"] = PbuildableAreaAll.geometry.intersection(frontYards.union_all())
        PbuildableAreaAllT["geometry"] = PbuildableAreaAll.geometry.intersection(frontYards.union_all())

        for parking in parkingOption:
            # create folder
            pathlib.Path(path + parking).mkdir(parents=True, exist_ok=True)
            # if there are valid parcels and is parking, find parcels that can fit a driveway
            if len(parcels.geometry) != 0 and parking == "parking":
                # find the parking lot buildable area (parcel - structures - tree preservation if required)
                PbuildAreaAll = PbuildableAreaAll if treeOption == "noTreePreservation" else PbuildableAreaAllT
                PbuildableArea = parcels.copy()
                PbuildableArea["geometry"] = parcels["Parcel_ID"].map(PbuildAreaAll.set_index("Parcel_ID").geometry)

                # run the ADU fit function
                parcelsTemp = parcels.copy()
                parcelsTemp["Full"] = parcelsTemp["Parcel_ID"].map(fullParcels.set_index("Parcel_ID").geometry)
                parcelsTemp["Front"] = parcelsTemp["Parcel_ID"].map(PbuildableArea.set_index("Parcel_ID").geometry)
                parcelsTemp["AtDet"] = parcelsTemp[["Attached_Count", "Detached_Count"]].max(axis=1)
                parcelsTemp["Ex"] = parcelsTemp["Existing_Count"]
                # return 0: works with parking and ADU
                # return 1: works with parking only (Existing_Count = 1)
                # return 2: nothing works, fail, drop
                parcels["Return_Code"] = parcelsTemp.apply(lambda r: ADUCheckParking(r.geometry, r.Front, r.Full, driveways, streetNetwork, r.AtDet, r.Ex), axis=1)
                parcels = parcels[parcels["Return_Code"] != 2].copy() # drop all that failed
                parcels.loc[parcels["Return_Code"] == 1, ["Attached_Count", "Detached_Count"]] = 0 # drop attached / existing for parking only ones
                parcels.drop(columns=["Return_Code"], inplace=True)
                print("file completed")

            # write to file
            parcels.to_file(path + parking + "/" + setback + FARLC + housingType + treeOption + yardOption + parking + ".gpkg", OVERWRITE="YES")
    '''

# === STEP 3: CONSOLIDATION ============================================================================================
def Step3():
    # lists of file path extensions
    setbacks = ["S5", "S10", "S20", "S30"]
    FARLCs = ["F.3", "F.5", "F.7", "F.9", "L20", "L40", "L60", "L80"]
    housingTypes = ["Single", "SingleMulti"]
    treePreservation = ["noTreePreservation", "treePreservation"]
    frontBackYard = ["backOnly", "frontAndBack"]
    parkingOption = ["noParking", "parking"]

    # create master dataframe
    masterDF = pd.DataFrame(columns=["Setback_Requirement(ft)", "FAR_&_Lot_Coverage_Requirement", "Multi-Family_Allowed",
                                     "Tree_Preservation_Required", "Front_Yard_Allowed", "Parking_Required",
                                     "Total_ADUs", "ADU_To_Parcel_Ratio", "Detached_ADUs", "Attached_ADUs", "Existing_ADUs",
                                     "Mean_Population_Density", "Mean_Age", "Mean_Walkscore", "Mean_Bikescore", "Mean_Transitscore"])

    # for every file, create a row in the master dataframe and calculate/add values
    for setback, FARLC, housingType, treeOption, yardOption, parking in itertools.product(
    setbacks, FARLCs, housingTypes, treePreservation, frontBackYard, parkingOption):
        # load parcels file
        path = ("../Output/" + setback + "/" + FARLC + "/" + housingType + "/" + treeOption + "/" + yardOption + "/" + parking + "/")
        parcels = gpd.read_file(path + setback + FARLC + housingType + treeOption + yardOption + parking + ".gpkg")

        # calculate averages
        totalADUs = len(parcels)
        totalExisting = parcels["Existing_Count"].sum()
        totalAttached = parcels["Attached_Count"].sum()
        totalDetached = parcels["Detached_Count"].sum()
        ADUtoParcelRatio = totalADUs / 38683
        popDensity = np.average(parcels["Population_Density"])
        age = np.average(parcels["Mean_Age"])
        walkscore = np.average(parcels["Walk_Score"])
        bikescore = np.average(parcels["Bike_Score"])
        transitscore = np.average(parcels["Transit_Score"])

        # remap variable names
        mapping = {"S5" : "5", "S10" : "10", "S20" : "20", "S30" : "30",
                   "F.3" : "FAR: 0.3", "F.5" : "FAR: 0.5", "F.7" : "FAR: 0.7", "F.9" : "FAR: 0.9",
                   "L20" : "LC: 20%", "L40" : "LC: 40%", "L60" : "LC: 60%", "L80" : "LC: 80%",
                   "Single" : "No", "SingleMulti" : "Yes", "noTreePreservation" : "No", "treePreservation" : "Yes",
                   "backOnly" : "No", "frontAndBack" : "Yes", "noParking" : "No", "parking" : "Yes"}
        setbackM, FARLCM, housingTypeM, treeOptionM, yardOptionM, parkingM = (
            mapping[setback], mapping[FARLC], mapping[housingType], mapping[treeOption], mapping[yardOption], mapping[parking])

        # create row
        masterDF.loc[len(masterDF)] = [setbackM, FARLCM, housingTypeM, treeOptionM, yardOptionM, parkingM,
                                       totalADUs, ADUtoParcelRatio, totalDetached, totalAttached, totalExisting,
                                       popDensity, age, walkscore, bikescore, transitscore]

    masterDF.to_csv("../Output/Master_Results.csv", index=False)


def ADUCheckTest():
    # box = gpd.read_file("../box2.gpkg")
    # parcels = gpd.read_file("../Output/Test1.gpkg")
    # parcels = parcels.overlay(box, how="intersection")
    # === TEST 3 ===
    # results = parcels.geometry.apply(ADUCheckBasic).apply(pd.Series)
    # parcels["Test"] = results[0]
    # parcels = parcels.drop(columns=[col for col in parcels.columns if parcels[col].dtype == "geometry"])
    # parcels = gpd.GeoDataFrame(parcels, geometry=results[1], crs="EPSG:2283")
    # parcels["Test"], parcels.geometry = parcels.geometry.apply(ADUCheckBasic)
    # parcels.to_file("../Output/Test3.gpkg", driver="GPKG", layer="FilteredFootprints")

    # === TEST 4 ===
    '''
    results = parcels.geometry.apply(SplitFrontBackYard).apply(pd.Series)
    frontYards = gpd.GeoDataFrame(geometry=results["Front_Yard"], crs="EPSG:2283")
    backYards = gpd.GeoDataFrame(geometry=results["Back_Yard"], crs="EPSG:2283")
    parcels = pd.concat([frontYards, backYards], ignore_index=True)
    parcels.to_file("../Output/Test4.gpkg", driver="GPKG", layer="FrontBackSplit")
    '''


    # === TEST 5 ===
    parcels = gpd.read_file("../Output/Step0_Parcels.gpkg", driver="GPKG", layer="ParcelStart")
    # load data
    driveways = gpd.read_file(drivewaysPath)
    streetNetwork = gpd.read_file(streetNetworkPath)
    fullParcels = gpd.read_file("../Output/Full_Parcels.gpkg")
    frontYards = gpd.read_file("../Output/Front_Yards.gpkg")

    parcelsTemp = parcels.copy()
    parcelsTemp["Full"] = parcelsTemp["Parcel_ID"].map(fullParcels.set_index("Parcel_ID").geometry)
    parcelsTemp["Front"] = parcelsTemp["Parcel_ID"].map(frontYards.set_index("Parcel_ID").geometry)
    parcels = parcelsTemp.apply(
        lambda r: ADUCheckParking(r.geometry, r.Front, r.Full, driveways, streetNetwork), axis=1)
    parcels.to_file("../Output/Test5.gpkg", driver="GPKG", layer="FilteredFootprints")