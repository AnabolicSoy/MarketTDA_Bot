

import os
from concurrent.futures import ThreadPoolExecutor

import gudhi as gd
import numpy as np
import pylab as pl



import matplotlib.pyplot as plt

from gudhi.wasserstein import wasserstein_distance
from gudhi.datasets.generators import points



def computePersistenceDistance( persistenceDiagram_1, persistenceDiagram_2 ):

    pd1 = np.array(persistenceDiagram_1)
    pd2 = np.array(persistenceDiagram_2)

    wassersteinDistance_1 = wasserstein_distance( pd1,pd2,order=1., internal_p=2.)

    wassersteinDistance_2 = wasserstein_distance( pd1,pd2,order=2., internal_p=2.)

    # no error argument: indicators are normalized, so an additive error of 0.1 would be too coarse
    aproxBottleneckDistance = gd.bottleneck_distance( pd1,pd2 )

    return wassersteinDistance_1 , wassersteinDistance_2 , aproxBottleneckDistance    

# returns the H0 and H1 diagrams, each an Nx2 array of [birth,death] with finite values only
# epsilon : max edge length, None picks the smallest value that still gives the full persistence

def computePersistence(pointCloud,epsilon = None):

    pointCloud = np.asarray(pointCloud,dtype = float)

    if epsilon is None:
        # past the enclosing radius one point is linked to all others, so no feature can be left alive
        distances = np.linalg.norm( pointCloud[:,None] - pointCloud[None] , axis = 2 )
        epsilon = distances.max(axis = 1).min() * (1 + 1e-9)

    ripsComplex = gd.RipsComplex( points = pointCloud , max_edge_length = epsilon)

    simplexTree = ripsComplex.create_simplex_tree( max_dimension = 1 )

    # removes the edges that do not change the persistence, the result is the same with far fewer triangles
    simplexTree.collapse_edges()

    # triangles are enough to close every loop of H1
    simplexTree.expansion(2)

    # without the flag the highest dimension is skipped, which would be H1 if no triangle is left
    simplexTree.compute_persistence( persistence_dim_max = True )

    diagrams = []

    for dimension in (0,1):

        diagram = np.array(simplexTree.persistence_intervals_in_dimension(dimension)).reshape(-1,2)

        if dimension == 0:
            # one component never dies, in every cloud: it carries no information
            diagram = np.delete( diagram , np.argmax(diagram[:,1]) , axis = 0 )

        # still alive at epsilon: the death is only known to be at or after it
        diagram[np.isinf(diagram[:,1]),1] = epsilon

        diagrams.append(diagram)

    return diagrams[0],diagrams[1]


DAY_MS = 24 * 60 * 60 * 1000

# topology period : ( candle interval , candle length , period length ) , 96 and 168 candles per period
PERIODS = { '1d' : ( '15m' , DAY_MS // 96 , DAY_MS ) , '1w' : ( '1h' , DAY_MS // 24 , 7 * DAY_MS ) }

# start of the period that contains this time, UTC ms. Weeks start on monday, 1970-01-01 was a thursday

def periodStart(time,periodMs):

    return time - (time - 4 * DAY_MS) % periodMs


THREADS = min( 8 , os.cpu_count() or 1 )   # gudhi and POT let the other threads run while they compute


# distances between the diagrams of two clouds in a row : [ B_H0,W1_H0,W2_H0, B_H1,W1_H1,W2_H1 ]

def computeCloudDistances(previous,current):

    # both clouds share one scale: the volume does not dominate, a calmer or wilder period
    # still shows as a difference, and nothing after the period is used
    std = np.vstack([previous,current]).std(axis = 0)
    std[std == 0] = 1

    previousDiagrams = computePersistence( previous / std )
    currentDiagrams = computePersistence( current / std )

    row = []

    for dimension in (0,1):
        W1,W2,B = computePersistenceDistance( previousDiagrams[dimension] , currentDiagrams[dimension] )
        row += [ float(B) , float(W1) , float(W2) ]

    return row


# distance between the diagrams of each period and the one right before it
# openTimes  : open time of each candle, UTC ms
# indicators : one row per candle, each candle is one point of the cloud
# returns rows of [periodStart,periodEnd, B_H0,W1_H0,W2_H0, B_H1,W1_H1,W2_H1]
# a period with missing candles or invalid values has no diagram, so the rows that need it are left out
# onPeriod   : called with ( rows done , total ) after each one , an exception there stops the rest

def computePeriodDistances(openTimes,indicators,candleMs,periodMs,onPeriod = None):

    indicators = np.asarray(indicators,dtype = float)

    candles = {}

    for row,time in enumerate(openTimes):
        candles.setdefault( periodStart(int(time),periodMs) , [] ).append(row)

    clouds = { start : indicators[rows] for start,rows in candles.items()
               if len(rows) == periodMs // candleMs and np.isfinite(indicators[rows]).all() }

    starts = [ start for start in clouds if start - periodMs in clouds ]

    with ThreadPoolExecutor(THREADS) as pool:

        distances = [ pool.submit( computeCloudDistances , clouds[start - periodMs] , clouds[start] ) for start in starts ]

        output = []

        try:
            for start,row in zip(starts,distances):

                output.append( [ start , start + periodMs ] + row.result() )

                if onPeriod is not None:
                    onPeriod( len(output) , len(starts) )

        finally:
            pool.shutdown( wait = False , cancel_futures = True )   # after an error, only the running ones finish

        return output



def generateDataManifold_Sphere(smp_,dim_,rad_):

    print("---------------------------- Generating Sphere Data -------------------------------")
    gen_points = points.sphere(n_samples = smp_, ambient_dim = dim_, radius = rad_, sample = "random")
    print(gen_points)
    print("----------------------------------------------------------------------------")

    return gen_points

def generateDataManifold_Torus(smp_,dim_):

    print("---------------------------- Generating Torus Data -------------------------------")
    gen_points = points.torus(n_samples = smp_, dim = dim_)
    print(gen_points)
    print("----------------------------------------------------------------------------")
    
    return gen_points
  
