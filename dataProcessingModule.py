
import numpy as np
import math
from itertools import combinations

QUARTER_HOUR_MS = 15 * 60 * 1000

def computeArrayBySTD(data_array):
    output_array = []

    # a series that never changes has no deviation, even when rounding leaves a tiny one
    std = np.nan if min(data_array) == max(data_array) else computeStandardDeviation(data_array)

    avg = sum(data_array)/len(data_array)

    for x in data_array:
        output_array.append( (x-avg)/std )
    
    return output_array # compute array by std

def computeStandardDeviation(data):
    
    avg = sum(data)/len(data)
    
    numerator = 0

    for x in data:
        numerator += (x-avg)*(x-avg)

    return np.sqrt(  (numerator / (len(data)))  ) # compute Standard Deviation

# Rule for every indicator: without enough history, or when it is not defined, the value
# is NaN (NULL in SQLite). Never a value taken from later candles, never infinity.

def safeDivide(numerator,denominator): # numbers or whole columns

    with np.errstate(divide = 'ignore',invalid = 'ignore'):
        return np.where( np.equal(denominator,0) , np.nan , np.divide(numerator,denominator) )[()]

def toLists(*series): # the rest of the program gets lists, where a + b joins and does not add

    return tuple( np.asarray(values).tolist() for values in series )

def toArray(rows): # as np.array(rows,dtype = float) , in parts : with years of candles it takes a while and the window can not answer during a single call

    parts = [ np.array(rows[first:first+2000],dtype = float) for first in range(0,len(rows),2000) ]

    return np.concatenate(parts) if parts else np.array(rows,dtype = float)

def ratioToPrevious(values): # values[x] / values[x-1]

    values = np.asarray(values,dtype = float)

    return safeDivide( values , np.concatenate([ [np.nan] , values[:-1] ]) )   # the first one has no previous

def ratioToMovingAverage(values,interval): # values[x] / average of the interval values ending at x

    return safeDivide( values , MovingAverage(values,interval) )

def takerMakerRatio(data): # ( volume - taker volume ) / taker volume

    return safeDivide( data[:,4] - data[:,6] , data[:,6] )

def priceRatios(data): # DHL , DOC , DHO , DLC

    openPrice,high,low,close = data.T[:4]

    return high / low * 100 , openPrice / close * 100 , high / openPrice * 100 , low / close * 100

def TangentDeltaModel(quantity_1lower,interval_1lower,quantity_2higher,interval_2higher):

    movAvg_1 = MovingAverage(quantity_1lower,interval_1lower)
    movAvg_2 = MovingAverage(quantity_2higher,interval_2higher)

    # arcTan (d 7MA / dx )
    # arcTan (d 30MA / dx )
    # delta ( arcTan (d 7MA / dx ) | arcTan (d 30MA / dx ) )

    angle_1 = np.arctan( ratioToPrevious(movAvg_1) * 100 - 100 )
    angle_2 = np.arctan( ratioToPrevious(movAvg_2) * 100 - 100 )

    return toLists( safeDivide(angle_1,angle_2) * 100 - 100 , angle_1 - angle_2 ) # Tangent Delta Model : relative , absolute

def MovingAverage(array,interval): # NaN until there are interval values

    interval = int(interval)
    values = np.array(array,dtype = float)

    sums = exactWindowSums(values,interval)

    if sums is not None:
        return [np.nan] * min(interval-1,len(values)) + (sums / interval).tolist()

    values = values.tolist()

    # fsum: the same values give exactly the same average in any order, so rounding does not
    # turn an average that did not move into a tiny change (and a huge ratio later)
    return [ np.nan if x < interval-1 else math.fsum(values[x-interval+1:x+1]) / interval
             for x in range(len(values)) ] # Moving Average (array,interval):

def exactWindowSums(values,interval): # the same as fsum of every interval values, much faster, or None if they do not fit

    missing = np.isnan(values)
    known = np.where(missing,0,values)
    sizes = np.abs(known[known != 0])

    if len(values) < interval or len(sizes) == 0 or np.isinf(sizes).any():
        return None

    # as whole numbers of the smallest step between two of them, the sums have no rounding
    # values of similar size fit in 64 bits, as the ranges, but not the volumes
    shift = 53 - int(np.frexp(sizes.min())[1])

    if np.frexp(sizes.max())[1] + shift + interval.bit_length() > 63:
        return None

    def windowSums(numbers): # the total may pass the 64 bits and start again, the difference of two totals is still right

        totals = np.concatenate(( [0] , np.cumsum(numbers,dtype = np.int64) ))
        return totals[interval:] - totals[:-interval]

    sums = np.ldexp( windowSums(np.ldexp(known,shift).astype(np.int64)).astype(float) , -shift )

    return np.where( windowSums(missing) > 0 , np.nan , sums ) # exactWindowSums

def EuclidianDistance(array1,array2):
    dimensions = len(array1)
    sumv = 0
    for x in range(dimensions):
        var = array1[x] - array2[x] 
        sumv += (var * var)
    return np.sqrt(sumv) # Euclidian Distance

def expandingStandardDeviation(values): # standard deviation of the values up to each position, NaN while fewer than two

    output = []
    count,mean,squares = 0,0.0,0.0

    for value in values:

        if not np.isnan(value):
            count += 1
            difference = value - mean
            mean += difference / count
            squares += difference * (value - mean)

        output.append( np.sqrt(squares / count) if count >= 2 else np.nan )

    return output # expanding standard deviation (same as computeStandardDeviation on the values so far)

def tradeCountAnomalyDetector(rawData):

    print("tradeCountAnomalyDetector")
    print(len(rawData))

    # change of each candle relative to the previous one, the first candle has none
    volumeDelta_Array     = [ (ratio*100)-100 for ratio in ratioToPrevious([ float(row[4]) for row in rawData ]) ]
    tradeCountDelta_Array = [ (ratio*100)-100 for ratio in ratioToPrevious([ float(row[5]) for row in rawData ]) ]

    # the threshold of each candle only knows the changes up to that candle
    volume_STD     = expandingStandardDeviation(volumeDelta_Array)
    tradeCount_STD = expandingStandardDeviation(tradeCountDelta_Array)

    anomalyArray = []

    for x in range(len(rawData)):

        a = abs(volumeDelta_Array[x])
        b = abs(tradeCountDelta_Array[x])

        # first candle, change relative to a candle without trades, or fewer than two changes to measure
        if np.isnan(a) or np.isnan(b) or np.isnan(volume_STD[x]) or np.isnan(tradeCount_STD[x]):
            anomalyArray.append( np.nan )
            continue

        volAbvStd_bool =  a > volume_STD[x]
        tcAbvStd_bool = b > tradeCount_STD[x]

        # direction match ?
        if (volumeDelta_Array[x] > 0 and tradeCountDelta_Array[x] > 0) or (volumeDelta_Array[x] < 0 and tradeCountDelta_Array[x] < 0):
            
            # STD Match ?
            if ( volAbvStd_bool == tcAbvStd_bool )  :
                anomalyArray.append( 0 )
            else :
                anomalyArray.append( 1 )
        
        # direction match ?
        else:

            # STD Match ?
            if ( volAbvStd_bool == tcAbvStd_bool )  :
                if volAbvStd_bool :
                      anomalyArray.append( 3 )
                else:
                      anomalyArray.append( 1 )
            else :
                  anomalyArray.append( 2 )
    
    return anomalyArray # trade Count Anomaly Detector

def computeCov(X,Y,normalizeData): # if data is normalized then its no longer Covariance, its correlation
   
    print("computeCov")

    # only the positions where both series have a value
    pairs = [ (x,y) for x,y in zip(X,Y,strict = True) if not (np.isnan(x) or np.isnan(y)) ]
    X = [ x for x,y in pairs ]
    Y = [ y for x,y in pairs ]

    # not defined with fewer than two pairs, nor the correlation with a series that never changes
    if len(pairs) < 2 or ( normalizeData and ( min(X) == max(X) or min(Y) == max(Y) ) ):
        return np.nan

    length = len(X)
    #print(len(X))
    #print(len(Y))
    Xavg = sum(X)/length

    Yavg = sum(Y)/length

    #print("Xavg = " + str(Xavg))

    #print("Yavg = " + str(Yavg))

    if normalizeData:
        
        xstd = computeStandardDeviation(X) 
        ystd = computeStandardDeviation(Y) 

        print("xstd = " + str(xstd))

        print("ystd = " + str(ystd))

 
    #print()
    #print("================f1=============================================")
    #print(X)
    #print("===============================================================")
    #print()
    #print(Y)

    output = 0

    sumVal = 0

    for x in range(length):
        sumVal += (X[x]-Xavg)*(Y[x]-Yavg)
        
    #print("===============f3===================")
    #print(sumVal)
    
    output = sumVal/(length-1)

    if normalizeData:
        output = safeDivide( sumVal/length , xstd * ystd )   # same divisor as the standard deviation, so it stays in [-1,1]
         
    #print("================= f4=================")
    #print(output)
    return output # compute cov


def tensorOp(m1, m2):

    output = []

    M1_row = len(m1[0])
    M1_col = len(m1)

    M2_row = len(m2[0])
    M2_col = len(m2)

    for x in range(M2_col):

        output.append([])

        for y in range(M1_row):

            output[x].append([])

    if M1_col != M2_row :
        return 0
    shapelen = M1_col
    #print( "cols = "+ str(len(output)) + " rows = "+ str(len(output[0])) )

    for x in range(M2_col):

        for y in range(M1_row):

            res = 0

            for i in range(shapelen):
              
                    res += m1[i][y] * m2[x][i]

            output[x][y] = res            

    return output # matrix / vector Computations

def MinkowskiNorm( floatArray : list [float] , p : float ):

    m = len(floatArray)

    sumV = 0

    for x in floatArray:

        sumV += np.float_power(abs(x),p)

    sumV = sumV/m
    return np.float_power(sumV,1/p)

def ZeroOrderIndicators_15m(jsonData):
    
    #DHL
    #DOC
    #DHO
    #DLC
    #DV
    #DTMR

    print("ZeroOrderIndicators --- Start")

    data = toArray(jsonData)

    DHL,DOC,DHO,DLC = priceRatios(data)
    
    DV  = ratioToPrevious(data[:,4]) * 100
    DP  = ratioToPrevious(data[:,3]) * 100
    DTC = ratioToPrevious(data[:,5]) * 100

    TMR  = takerMakerRatio(data)
    DTMR = ratioToPrevious(TMR)

    return toLists(DHL,DOC,DHO,DLC,DV,DTMR,DP,DTC) # Zero Order Indicators 15m

def ZeroOrderIndicators_1h(jsonData):

    #DHL
    #DOC
    #DHO
    #DLC
    #DV
    #DVM8
    #DTMR
    #DTMRMA8

    print("ZeroOrderIndicators --- Start")
    data = toArray(jsonData)

    DHL,DOC,DHO,DLC = priceRatios(data)
    


    DV  = ratioToPrevious(data[:,4]) * 100
    DP  = ratioToPrevious(data[:,3]) * 100
    DTC = ratioToPrevious(data[:,5]) * 100

    DVM8 = ratioToMovingAverage(data[:,4],8) * 100

    TMR     = takerMakerRatio(data)
    DTMR    = ratioToPrevious(TMR)
    DTMRMA8 = ratioToMovingAverage(TMR,8)

    print("ZeroOrderIndicators --- End")

    return toLists(DHL,DOC,DHO,DLC,DV,DVM8,DTMR,DTMRMA8,DP,DTC) # Zero Order Indicators 1h

def ZeroOrderIndicators_1d(jsonData):

    print("ZeroOrderIndicators --- Start")
 
    data = toArray(jsonData)

    print( " row Lenght : " + str(len(data)) )
    print( " col Lenght : " + str(len(data[0])) )

    # ( open , high , low , close , volume , trade count , taker volume )

    # DHL     # delta ( High | Low   ) %
    # DOC     # delta ( Open | Close ) % 
    # DHO     # delta ( High | Open  ) %
    # DLC     # delta ( Low  | Close  ) %


    DHL,DOC,DHO,DLC = priceRatios(data)
      
    # DV      # delta ( volume N | volume N-1 ) %

    # DVM7    # delta ( Volume Moving Average 7   TimeUnit | Volume ) %
    # DVM25   # delta ( Volume Moving Average 25  TimeUnit | Volume ) % 
    # DVM50   # delta ( Volume Moving Average 50  TimeUnit | Volume ) %
    # DVM100  # delta ( Volume Moving Average 100 TimeUnit | Volume ) % 
    # DVM200  # delta ( Volume Moving Average 200 TimeUnit | Volume ) %

    DV  = ratioToPrevious(data[:,4]) * 100
    DP  = ratioToPrevious(data[:,3]) * 100
    DTC = ratioToPrevious(data[:,5]) * 100

    DVM7, DVM25, DVM50, DVM100, DVM200 = [
        ratioToMovingAverage(data[:,4],interval) * 100 for interval in (7,25,50,100,200) ]

    # --- pre computation --- #   
    # --- Maker volume = (Volume - Taker volume)
    # --- compute log 10 taker maker ratio
    # --- compute TMR Moving Average 7 14 21

    # DTMRV7  # delta (  7  TimeUnit Moving Average | TMR ) %
    # DTMRV14 # delta (  14 TimeUnit Moving Average | TMR ) %
    # DTMRV21 # delta (  21 TimeUnit Moving Average | TMR ) %
    
    # DTMR    # delta ( taker maker ratio N-1 | taker maker ratio N ) %     
    
    # DVTCMA7  # delta ( Volume to trade count ratio Moving Average 7 TimeUnits | Volume to trade count ratio )
    # DTC     # delta ( trade Count N-1 | trade Count N ) %
    # DVTCR   # delta ( volume to trade count ratio N-1 | volume to trade count ratio N ) % 

    TMR  = takerMakerRatio(data)
    DTMR = ratioToPrevious(TMR)

    DTMRMA7, DTMRMA14, DTMRMA21 = [ ratioToMovingAverage(TMR,interval) for interval in (7,14,21) ]

    print("ZeroOrderIndicators --- End")


    return toLists(DHL,DOC,DHO,DLC,DV,DVM7,DVM25,DVM50,DVM100,DVM200,DTMR,DTMRMA7,DTMRMA14,DTMRMA21,DP,DTC) # Zero Order Indicators(jsonData):

def FirstOrderIndicators(rawData,DHL,DOC, DHO, DLC,DV):

    #Delta_HO_LC    dif from High Open delta to Low Close Delta, how much of a push upwards or downwards there was in relation to eachother, or how symetrical was the up and down push 
    #Delta_HL_OC    dif from total day price change and open close price change

    # AvgVolPerTrade   Volume/TradeCount

    # Delta_DeltaVolume_DeltaTradeCount


    openPrice,close,volume,tradeCount = toArray(rawData).T[[0,3,4,5]]

    avgVolPerTrade = safeDivide(volume,tradeCount)

    deltaHOLC = np.divide(DHO,DLC)
    deltaHLOC = np.divide(DHL,DOC)

    priceChangePerTrade = safeDivide( close / openPrice * 100 - 100 , tradeCount )

    delta_Percent_arcTan_7MA30MA , delta_Absolute_arcTan_7MA30MA = TangentDeltaModel(close,7,close,30)

    primitives = np.array([ DHL , DOC , DHO , DLC , DV ])    # Euclidian Distance Primitive Values ( DHL DOC DHO DLC DV )

    # the first candle has no previous one
    euclidDistancePrimitive = np.concatenate([ [np.nan] , EuclidianDistance( primitives[:,:-1] , primitives[:,1:] ) ])


    return toLists(avgVolPerTrade,priceChangePerTrade,deltaHOLC,deltaHLOC,delta_Percent_arcTan_7MA30MA,delta_Absolute_arcTan_7MA30MA,euclidDistancePrimitive) # first order indicators

def SecondOrderIndicators(data):




    pass # second order indicators



def surjectiveMapLocalContinuity( baseSpace , ImageSpace ) -> list[float]: # from baseSpace to ImageSpace, the proximity of the neighbors in the imageSpace is computed and appen ded into an output array
    
    pass


def nestedVertexComputation_1h_to_15m( data_1h, openTimes_1h, data_15m, openTimes_15m ):

    # A 1h candle is compared with the 4 point simplex of the 15m candles opened inside it,
    # using the columns both intervals share: DHL, DOC, DHO, DLC, DV, DTMR.
    # An hour without its four 15m candles has no simplex and its values are NaN.

    print("-------nestedVertexComputation_1h_to_15m-------")

    row_15m = { time : x for x,(time,_) in enumerate(zip(openTimes_15m,data_15m,strict = True)) }

    # every element is the column with all the hours, so each distance is computed once and not once per hour
    main = toArray([ [ row[c] for c in (0,1,2,3,4,6) ] for row,_ in zip(data_1h,openTimes_1h,strict = True) ]).reshape(-1,6).T

    data_15m = toArray([ row[:6] for row in data_15m ] + [ [np.nan] * 6 ]).T   # the last one stands for a missing candle

    vertices = [ data_15m[ : , [ row_15m.get(openTime + i*QUARTER_HOUR_MS,-1) for openTime in openTimes_1h ] ] for i in range(4) ]

    vertexToMain = np.mean([ EuclidianDistance(main,v) for v in vertices ],axis = 0)

    # mean of the six edges = each vertex against the other three (YOLO.drawio)
    vertexToVertex = np.mean([ EuclidianDistance(a,b) for a,b in combinations(vertices,2) ],axis = 0)

    return toLists( vertexToMain , vertexToVertex , vertexToMain - vertexToVertex ) # nested Vertex Computation 1h to 15m

def operatorAnalysis( proc_Data , avgVolPerTrade , priceChangePerTrade , timeFrameStr ):
    print(" ============= operatorAnalysis ================= ")

    dtmrID = { '1d' : 10 , '1h' : 6 , '15m' : 5 }[timeFrameStr]   # column of DTMR in the zero order table

    proc_Data = toArray(proc_Data)   # NULL in the database becomes NaN

    print( " raw Data len = " + str( len( proc_Data ) ))
    print( " avgVolPerTrade Data len = " + str( len( avgVolPerTrade ) ))
    print( " priceChangePerTrade Data len = " + str( len( priceChangePerTrade ) ))
        
    DHL,DOC,DHO,DLC = proc_Data.T[:4]

    # every element is the column with all the candles, so tensorOp runs once and not once per candle
    rowVec = [ [ proc_Data[:,4] ] , [ proc_Data[:,dtmrID] ] ]
    colVec = [ [ np.array(avgVolPerTrade,dtype = float) , np.array(priceChangePerTrade,dtype = float) ] ]

    operators = ( [ [ DHL , DOC ] , [ DHO , DLC ] ] ,
                  [ [ DHO , DOC ] , [ DHL , DLC ] ] ,
                  [ [ DHL , DLC ] , [ DHO , DOC ] ] )

    # one 1x1 state for each candle
    return toLists(*[ tensorOp( tensorOp(rowVec,operator) , colVec )[0][0].reshape(-1,1,1) for operator in operators ]) # operator analysis

def secondOrderDelta(rawData):

    #close [3] 
    #volume [4]
    #tradecount [5]
    #makerVolume [6]

    # ratio of the ratios to the previous candle, needs three candles
    return toLists(*[ ratioToPrevious( ratioToPrevious([ float(row[column]) for row in rawData ]) )
                      for column in (3,4,5,6) ]) # second order delta

def InterUnitPriceDelta_01(rawData):

    PriceDelta = []
    
    temp = []

    for x in rawData:
        temp.append(float(x[3]))

    for x in range(1,len(temp)):
       
        PriceDelta.append( (temp[x]/temp[x-1]) - 1 )

    return PriceDelta # interday Price Delta