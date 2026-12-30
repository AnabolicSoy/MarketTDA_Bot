

import os
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Lock

os.environ.setdefault("POT_BACKEND_DISABLE_TENSORFLOW","1")   # POT computes the Wasserstein distance with numpy, but it also loads TensorFlow if it can, which takes seconds

import numpy as np

# gudhi is imported where it is used : the window opens earlier without it
# it takes seconds the first time , the window calls this in the background to answer meanwhile

def LoadPackages():

    import sklearn   # first : POT , that gudhi.wasserstein uses , needs the msvcp140.dll that it brings , not every Windows has one
    import gudhi.wasserstein
    import gudhi.sklearn.rips_persistence



def computePersistenceDistance( persistenceDiagram_1, persistenceDiagram_2 ):

    LoadPackages()

    import gudhi as gd
    from gudhi.wasserstein import wasserstein_distance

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

    from gudhi.sklearn.rips_persistence import RipsPersistence

    rips = RipsPersistence( homology_dimensions = [0,1] , threshold = np.inf if epsilon is None else epsilon )

    (H0,H1), = rips.fit_transform( [ np.asarray(pointCloud,dtype = float) ] )

    # one component never dies, in every cloud: it carries no information
    H0 = np.delete( H0 , np.argmax(H0[:,1]) , axis = 0 )

    if epsilon is not None:
        # still alive at epsilon: the death is only known to be at or after it
        for diagram in (H0,H1):
            diagram[np.isinf(diagram[:,1]),1] = epsilon

    return H0,H1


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
# onPeriod   : called with ( rows done , total ) after each one and often while it waits for the next , an exception there stops the rest
# known      : rows from before , by periodStart , that are not computed again. The candles of a past period never change
#              after a change in this module or in the indicators , run "Clear and Process Raw Data" once

def computePeriodDistances(openTimes,indicators,candleMs,periodMs,onPeriod = None,known = {}):

    indicators = np.asarray(indicators,dtype = float)

    candles = {}

    for row,time in enumerate(openTimes):
        candles.setdefault( periodStart(int(time),periodMs) , [] ).append(row)

    clouds = { start : indicators[rows] for start,rows in candles.items()
               if len(rows) == periodMs // candleMs and np.isfinite(indicators[rows]).all() }

    starts = [ start for start in clouds if start - periodMs in clouds ]

    submitting = Lock()

    def waitForTheLast():

        with submitting:
            pass

    with ThreadPoolExecutor(THREADS,initializer = waitForTheLast) as pool:

        with submitting:   # the threads start after it : with years of candles , sharing the interpreter with them made this take seconds
            distances = { start : pool.submit( computeCloudDistances , clouds[start - periodMs] , clouds[start] ) for start in starts if start not in known }

        output = []

        try:
            for start in starts:

                if start in known:
                    output.append( known[start] )
                    continue

                while onPeriod is not None and not wait( [distances[start]] , timeout = 0.05 ).done:
                    onPeriod( len(output) , len(starts) )

                output.append( [ start , start + periodMs ] + distances[start].result() )

                if onPeriod is not None:
                    onPeriod( len(output) , len(starts) )

        finally:
            pool.shutdown( wait = False , cancel_futures = True )   # after an error, only the running ones finish

        return output



def generateDataManifold_Sphere(smp_,dim_,rad_):

    from gudhi.datasets.generators import points

    print("---------------------------- Generating Sphere Data -------------------------------")
    gen_points = points.sphere(n_samples = smp_, ambient_dim = dim_, radius = rad_, sample = "random")
    print(gen_points)
    print("----------------------------------------------------------------------------")

    return gen_points

def generateDataManifold_Torus(smp_,dim_):

    from gudhi.datasets.generators import points

    print("---------------------------- Generating Torus Data -------------------------------")
    gen_points = points.torus(n_samples = smp_, dim = dim_)
    print(gen_points)
    print("----------------------------------------------------------------------------")
    
    return gen_points
  
