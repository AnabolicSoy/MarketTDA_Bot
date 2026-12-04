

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

    aproxBottleneckDistance = gd.bottleneck_distance( pd1,pd2, 0.1) 

    return wassersteinDistance_1 , wassersteinDistance_2 , aproxBottleneckDistance    

def computePersistence(pointCloud,epsilon):

    ripsComplex = gd.RipsComplex( points = pointCloud , max_edge_length = epsilon)

    simplexTree = ripsComplex.create_simplex_tree( max_dimension = 3 )

    simplexTree.compute_persistence()
  
    data = simplexTree.persistence()
    
    retval = []

    for x in data:
        retval.append([ x[1][0],x[1][1] ])

    return retval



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
  
