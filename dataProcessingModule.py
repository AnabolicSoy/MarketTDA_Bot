
from cmath import e
import TopologyModule as tpm
import numpy as np

def computeArrayBySTD(data_array):
    output_array = []

    std = computeStandardDeviation(data_array)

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

def TangentDeltaModel(quantity_1lower,interval_1lower,quantity_2higher,interval_2higher):

    print("---------TangentDeltaModel----------")

    print("quantity_1lower " + str(quantity_1lower))
    print("quantity_2higher " + str(quantity_2higher))
    print("interval_1lower " + str(interval_1lower))
    print("interval_2lower " + str(interval_2higher))

    movAvg_1 = MovingAverage(quantity_1lower,interval_1lower,True)

    count = 0

    preset = 0
    
    for x in movAvg_1:
        if int(x) != 0:
            preset = x
            break
    
    for x in movAvg_1:
   
        if int(x) == 0:
            movAvg_1[count]= preset   
            count += 1
        else: 
            break
        

    movAvg_2 = MovingAverage(quantity_2higher,interval_2higher,True)
    count = 0
    preset_2 = 0

    for x in movAvg_2:
        if int(x) != 0:
            preset_2 = x
            break
    
    for x in movAvg_2:
        if int(x) == 0:
            movAvg_2[count] = preset_2     
            count += 1
        else: 
            break

    print("------------------------------------")

    print(movAvg_1)

    print("------------------------------------")

    # arcTan (d 7MA / dx )
    # arcTan (d 30MA / dx )
    # delta ( arcTan (d 7MA / dx ) | arcTan (d 30MA / dx ) )

    outputRel = []
    outputAbs = []
    
    outputRel.append(0)
    outputAbs.append(0)

    for x in range( 1 , len( movAvg_1  )):
        
        v1 =   (  np.arctan  ( ( ( float(movAvg_1[x]) / float(movAvg_1[x-1]) ) *100 ) -100 ) )
        v2 =   (  np.arctan  ( ( ( float(movAvg_2[x]) / float(movAvg_2[x-1]) ) *100 ) -100 ) )
        
        outputRel.append( ( ( v1 / v2 ) * 100 ) - 100 )
        outputAbs.append( v1 - v2 ) 

    outputRel[0] = outputRel[1]
    outputAbs[0] = outputAbs[1]

    return outputRel,outputAbs # Tangent Delta Model

def MovingAverage(array,interval,skipStart):
    print("MovingAverage : arrayLen: " + str(len(array)) + " interval: " + str(interval) + " skipStart: " + str(skipStart))
    outputArray = []
    interval = int(interval)
    count = 0

    for x in range(len(array)):
        
        vsum = 0
    
        if count < interval:
            for y in range(count):
                vsum += array[x-y]
        else:
            for y in range(interval):
                vsum += array[x-y]

        outputArray.append(vsum/interval)
        count += 1
    if skipStart and len(array) > interval:
        for x in range(interval):
            outputArray[x] = 0


    return outputArray # Moving Average (array,interval,skipStart):

def EuclidianDistance(array1,array2):
    dimensions = len(array1)
    sumv = 0
    for x in range(dimensions):
        var = array1[x] - array2[x] 
        sumv += (var * var)
    return np.sqrt(sumv) # Euclidian Distance

def tradeCountAnomalyDetector(rawData):

    print("tradeCountAnomalyDetector")
    print(len(rawData))

    tradeCountDelta_Array = []
    volumeDelta_Array = []

    for x in range(len(rawData)-1):

        volumeDelta_Array.append(      ((float(rawData[x][4]) / float(rawData[x+1][4]))*100)-100   )
        tradeCountDelta_Array.append(  ((float(rawData[x][5]) / float(rawData[x+1][5]))*100)-100   ) 

    tradeCount_STD = computeStandardDeviation(tradeCountDelta_Array)
    volume_STD     = computeStandardDeviation(volumeDelta_Array)

    anomalyArray = []

    for x in range(len(rawData)-1):

        a = volumeDelta_Array[x] 
        b = volumeDelta_Array[x] 
        
        if a < 0: 
            a*= -1
        if b < 0: 
            b*= -1
        
        volAbvStd_bool =  a > volume_STD 
        tcAbvStd_bool = b > tradeCount_STD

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
        output = output / ( xstd * ystd )
         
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

        sumV += np.float_power(x,p)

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

    data = np.array(jsonData,dtype = float)

    DHL = []
    DOC = []
    DHO = []
    DLC = []

    for x in data:

        DHL.append( (x[1] / x[2])*100 )
        DOC.append( (x[0] / x[3])*100 )
        DHO.append( (x[1] / x[0])*100 )
        DLC.append( (x[2] / x[3])*100 )
    
    DV = []

    DP  = []

    DTC = []

    lastVal = data[0][4]
    lastPriceVal = data[0][3]
    lastTCVal = data[0][5]

    for x in range(len(data)):
        
        DV.append(  ( data[x][4] / lastVal ) * 100 )

        lastVal = data[x][4]

        DP.append(  ( data[x][3] / lastPriceVal ) * 100  )
        
        lastPriceVal = data[x][3]
        
        DTC.append( ( data[x][5] / lastTCVal ) * 100 )
        
        lastTCVal = data[x][5]
     
    TMR = []

    for x in range(len(data)): 
       
        TMR.append(  (data[x][4] - data[x][6])/data[x][6]  )

    DTMR = []

    lastVal = TMR[0]

    for x in range(len(TMR)):
        
        DTMR.append(     TMR[x] / lastVal )
        
        lastVal = TMR[x]

    return DHL,DOC,DHO,DLC,DV,DTMR,DP,DTC # Zero Order Indicators 15m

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
    data = np.array(jsonData,dtype = float)

    DHL = []
    DOC = []
    DHO = []
    DLC = []

    for x in data:

        DHL.append( (x[1] / x[2])*100 )
        DOC.append( (x[0] / x[3])*100 )
        DHO.append( (x[1] / x[0])*100 )
        DLC.append( (x[2] / x[3])*100 )
    


    volumeArray = []

    for x in data:
        volumeArray.append(x[4])

    VMA8 = MovingAverage(volumeArray,8,True)

    DVM8 = []


    DV = []

    DP  = []

    DTC = []

    lastVal = data[0][4]
    lastPriceVal = data[0][3]
    lastTCVal = data[0][5]

    for x in range(len(data)):
        
        DV.append( ( data[x][4] / lastVal ) * 100 )
        DVM8.append(   ( data[x][4] / VMA8[x]   ) * 100 )
        
        lastVal = data[x][4]

        DP.append(  ( data[x][3] / lastPriceVal ) * 100  )
        
        lastPriceVal = data[x][3]
        
        DTC.append( ( data[x][5] / lastTCVal ) * 100 )
        
        lastTCVal = data[x][5]



    TMR = []

    for x in range(len(data)): 
       
        TMR.append(  (data[x][4] - data[x][6])/data[x][6]  )

    TMRMA8 = MovingAverage(TMR,8,True)

    DTMR = []
    DTMRMA8 = []

    lastVal = TMR[0]

    for x in range(len(TMR)):
        
        DTMR.append(     TMR[x] / lastVal )
        
        DTMRMA8.append(  TMR[x] / TMRMA8[x]  )

        lastVal = TMR[x]



    print("ZeroOrderIndicators --- End")

    return DHL,DOC,DHO,DLC,DV,DVM8,DTMR,DTMRMA8,DP,DTC # Zero Order Indicators 1h

def ZeroOrderIndicators_1d(jsonData):

    print("ZeroOrderIndicators --- Start")
 
    data = np.array(jsonData,dtype = float)

    print( " row Lenght : " + str(len(data)) )
    print( " col Lenght : " + str(len(data[0])) )

    # ( open , high , low , close , volume , trade count , taker volume )

    # DHL     # delta ( High | Low   ) %
    # DOC     # delta ( Open | Close ) % 
    # DHO     # delta ( High | Open  ) %
    # DLC     # delta ( Low  | Close  ) %


    DHL = []
    DOC = []
    DHO = []
    DLC = []

    for x in data:

        DHL.append( (x[1] / x[2])*100 )
        DOC.append( (x[0] / x[3])*100 )
        DHO.append( (x[1] / x[0])*100 )
        DLC.append( (x[2] / x[3])*100 )
      
    # DV      # delta ( volume N | volume N-1 ) %

    # DVM7    # delta ( Volume Moving Average 7   TimeUnit | Volume ) %
    # DVM25   # delta ( Volume Moving Average 25  TimeUnit | Volume ) % 
    # DVM50   # delta ( Volume Moving Average 50  TimeUnit | Volume ) %
    # DVM100  # delta ( Volume Moving Average 100 TimeUnit | Volume ) % 
    # DVM200  # delta ( Volume Moving Average 200 TimeUnit | Volume ) %

    volumeArray = []

    for x in data:
        volumeArray.append(x[4])

    DV = []

    VMA7 = MovingAverage(volumeArray,7,True)
    VMA25 = MovingAverage(volumeArray,25,True)
    VMA50 = MovingAverage(volumeArray,50,True)
    VMA100 = MovingAverage(volumeArray,100,True)
    VMA200 = MovingAverage(volumeArray,200,True)

    DVM7 = []
    DVM25 = []
    DVM50 = []
    DVM100 = []
    DVM200 = []

    lastVal = data[0][4]
       
    DP  = []

    DTC = []

    lastVal = data[0][4]
    lastPriceVal = data[0][3]
    lastTCVal = data[0][5]

    for x in range(len(data)):
        
        DV.append( ( data[x][4] / lastVal ) * 100 )

        DVM7.append(   ( data[x][4] / VMA7[x]   ) * 100 )
        DVM25.append(  ( data[x][4] / VMA25[x]  ) * 100 )
        DVM50.append(  ( data[x][4] / VMA50[x]  ) * 100 )
        DVM100.append( ( data[x][4] / VMA100[x] ) * 100 )
        DVM200.append( ( data[x][4] / VMA200[x] ) * 100 )

        lastVal = data[x][4]

        DP.append(  ( data[x][3] / lastPriceVal ) * 100  )
        
        lastPriceVal = data[x][3]
        
        DTC.append( ( data[x][5] / lastTCVal ) * 100 )
        
        lastTCVal = data[x][5]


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

    TMR = []
    #L10TMR = []

    for x in range(len(data)): # taker maker ratio
        #L10TMR.append( np.log10( (data[x][4] - data[x][6])/data[x][6] ) )
        TMR.append(  (data[x][4] - data[x][6])/data[x][6]  )

    TMRMA7 = MovingAverage(TMR,7,True)
    TMRMA14 = MovingAverage(TMR,14,True)
    TMRMA21 = MovingAverage(TMR,21,True)

    DTMR = []
    DTMRMA7 = []
    DTMRMA14 = []
    DTMRMA21 = []

    lastVal = TMR[0]

    for x in range(len(TMR)):
        
        DTMR.append(     TMR[x] / lastVal )
        
        DTMRMA7.append(  TMR[x] / TMRMA7[x]  )
        DTMRMA14.append( TMR[x] / TMRMA14[x] )
        DTMRMA21.append( TMR[x] / TMRMA21[x] )

        lastVal = TMR[x]

    print("ZeroOrderIndicators --- End")


    return DHL,DOC,DHO,DLC,DV,DVM7,DVM25,DVM50,DVM100,DVM200,DTMR,DTMRMA7,DTMRMA14,DTMRMA21,DP,DTC # Zero Order Indicators(jsonData):



def FirstOrderIndicators(rawData,DHL,DOC, DHO, DLC,DV):
    
    print(rawData)

    dataLength = len(DHL)

    #Delta_HO_LC    dif from High Open delta to Low Close Delta, how much of a push upwards or downwards there was in relation to eachother, or how symetrical was the up and down push 
    #Delta_HL_OC    dif from total day price change and open close price change

    # AvgVolPerTrade   Volume/TradeCount

    # Delta_DeltaVolume_DeltaTradeCount


    
    priceCloseValues = []    # close

    for x in rawData:
        priceCloseValues.append(float(x[3]))




    avgVolPerTrade = []

    for x in range(len(rawData)):
        avgVolPerTrade.append( float(rawData[x][4])/float(rawData[x][5]) )


    deltaHOLC = []
    deltaHLOC = []
    
    for x in range(len(DHL)):
        deltaHOLC.append( DHO[x] / DLC[x] )
        deltaHLOC.append( DHL[x] / DOC[x] )



    priceChangePerTrade = []

    for x in range(len(rawData)):
        priceChangePerTrade.append ( ( ( (float(rawData[x][3])/float(rawData[x][0]))*100)-100)/float(rawData[x][5]) )



    delta_Percent_arcTan_7MA30MA , delta_Absolute_arcTan_7MA30MA = TangentDeltaModel(priceCloseValues,7,priceCloseValues,30)  

    euclidDistancePrimitive = []    # Euclidian Distance Primitive Values ( DHL DOC DHO DLC DV )
    
    euclidDistancePrimitive.append(0)

    for x in range( 1 , dataLength ):
                
        euclidDistancePrimitive.append( EuclidianDistance( [ DHL[x-1] ,DOC[x-1] ,DHO[x-1] ,DLC[x-1] , DV[x-1] ] ,[ DHL[x] ,DOC[x] ,DHO[x] ,DLC[x] , DV[x] ]   )  )

    euclidDistancePrimitive[0] = sum(euclidDistancePrimitive)/dataLength


    return  avgVolPerTrade,priceChangePerTrade,deltaHOLC,deltaHLOC,delta_Percent_arcTan_7MA30MA, delta_Absolute_arcTan_7MA30MA , euclidDistancePrimitive # first order indicators

def SecondOrderIndicators(data):




    pass # second order indicators



def surjectiveMapLocalContinuity( baseSpace , ImageSpace ) -> list[float]: # from baseSpace to ImageSpace, the proximity of the neighbors in the imageSpace is computed and appen ded into an output array
    
    pass


def nestedVertexComputation_1h_to_15m( data_1h, data_15m ):
  
   print("-------nestedVertexComputation_1h_to_15m-------")

   array = []
   count = 0
   
   # set data array

   for x in data_1h:

       array.append([])
       
       array[-1].append(x)
       
       for y in range(4):

           array[-1].append(data_15m[count])

           count += 1
 

   # compute avg dist between sub data vertexes

   print("Part 1")

   array_vertexToVertex = []

   for x in range(len(array)): # for each 1h interval       
       
       distArray = []

       for i in range(4): # compute avg dist for each 15min sub vertex
           
           distArray.append(0)
           for j in range(4):
         
               distArray[-1] += EuclidianDistance( array[x][1+i],array[x][1+j] )
           distArray[-1] = distArray[-1]/4

       array_vertexToVertex.append( ((distArray[0] + distArray[1] + distArray[2] + distArray[3] )/4 ))

   print("Part 2")

   array_vertexToMain = []

   for x in range(len(array)):
       
       refArray =  [ data_1h[x][0],data_1h[x][1],data_1h[x][2],data_1h[x][3],data_1h[x][4],data_1h[x][6] ]
       
       distArray = []

       for j in range(4):

           distArray.append(EuclidianDistance( refArray,array[x][1+j] ))
   
       array_vertexToMain.append( ( (distArray[0] + distArray[1] + distArray[2] + distArray[3])/4) ) 

   
   delta_array = []
       
   for x in range(len(array_vertexToMain)):
       
       delta_array.append( (array_vertexToMain[x] - array_vertexToVertex[x]) )

   return array_vertexToMain,array_vertexToVertex,delta_array # nested Vertex Computation 1h to 15m

def operatorAnalysis( proc_Data , avgVolPerTrade , priceChangePerTrade , timeFrameStr ):
    print(" ============= operatorAnalysis ================= ")
    dtmrID = -1

    if(timeFrameStr == '1d'):
            dtmrID = 10
    
    elif(timeFrameStr == '1h'):
            dtmrID = 6
    
    elif(timeFrameStr == '15m'):
            dtmrID = 5

    print( " raw Data len = " + str( len( proc_Data ) ))
    print( " avgVolPerTrade Data len = " + str( len( avgVolPerTrade ) ))
    print( " priceChangePerTrade Data len = " + str( len( priceChangePerTrade ) ))
        
    stateArray_1 = []
    stateArray_2 = []
    stateArray_3 = []
    
    rowVec = []
    colVec = []
    
    opertator_1 = []
    opertator_2 = []
    opertator_3 = []

    for x in range(len(proc_Data)):

        rowVec.append( [ [ proc_Data[x][4] ] , [ proc_Data[x][dtmrID] ] ] )
        
        #colVec.append( [ [  proc_Data[x][4]  ,  proc_Data[x][dtmrID]  ] ] )
        colVec.append( [ [ avgVolPerTrade[x] , priceChangePerTrade[x] ] ] )

        opertator_1.append( [  [ proc_Data[x][0] , proc_Data[x][1] ] , [ proc_Data[x][2] , proc_Data[x][3] ] ] )
        opertator_2.append( [  [ proc_Data[x][2] , proc_Data[x][1] ] , [ proc_Data[x][0] , proc_Data[x][3] ] ] )
        opertator_3.append( [  [ proc_Data[x][0] , proc_Data[x][3] ] , [ proc_Data[x][2] , proc_Data[x][1] ] ] )

    #print("--------rowVec------colVec------opertator_1--------")

    #print(rowVec)
    #print(colVec)
    #print(opertator_1)

    #print("---------------------------------------------------")

    for x in range(len( proc_Data )):
        
        intermediate_vector_1 = tensorOp(rowVec[x],opertator_1[x])
        intermediate_vector_2 = tensorOp(rowVec[x],opertator_2[x])
        intermediate_vector_3 = tensorOp(rowVec[x],opertator_3[x])

        stateArray_1.append( tensorOp(intermediate_vector_1,colVec[x])) 
        stateArray_2.append( tensorOp(intermediate_vector_2,colVec[x])) 
        stateArray_3.append( tensorOp(intermediate_vector_3,colVec[x])) 

    return stateArray_1,stateArray_2,stateArray_3 # operator analysis

def secondOrderDelta(rawData):

    #close [3] 
    #volume [4]
    #tradecount [5]
    #makerVolume [6]

    closeRatio = []
    volumeRatio = []
    tradeCountRatio = []
    makerVolumeRatio = []

    secondOrderDelta_Close = []
    secondOrderDelta_Volume = []
    secondOrderDelta_TradeCount = []
    secondOrderDelta_MakerVolume = []
    
    secondOrderDelta_Close.append(0)
    secondOrderDelta_Close.append(0)

    secondOrderDelta_Volume.append(0)
    secondOrderDelta_Volume.append(0)
    
    secondOrderDelta_TradeCount.append(0) 
    secondOrderDelta_TradeCount.append(0) 
    
    secondOrderDelta_MakerVolume.append(0) 
    secondOrderDelta_MakerVolume.append(0) 


    for x in range( 1 , len(rawData) ):
        
        closeRatio.append(       ( ( float(rawData[x][3])/float(rawData[x-1][3]) ))  )
        volumeRatio.append(      ( ( float(rawData[x][4])/float(rawData[x-1][4]) ))  )
        tradeCountRatio.append(  ( ( float(rawData[x][5])/float(rawData[x-1][5]) ))  )
        makerVolumeRatio.append( ( ( float(rawData[x][6])/float(rawData[x-1][6]) ))  )
    
    for x in range( 1 , len(closeRatio) ):
        
        secondOrderDelta_Close.append(                    (closeRatio[x]/closeRatio[x-1]) )
        secondOrderDelta_Volume.append(                 (volumeRatio[x]/volumeRatio[x-1]) )
        secondOrderDelta_TradeCount.append(     (tradeCountRatio[x]/tradeCountRatio[x-1]) )
        secondOrderDelta_MakerVolume.append(  (makerVolumeRatio[x]/makerVolumeRatio[x-1]) )

    secondOrderDelta_Close[0] = secondOrderDelta_Close[2]
    secondOrderDelta_Close[1] = secondOrderDelta_Close[2]
    
    secondOrderDelta_Volume[0] = secondOrderDelta_Volume[2]
    secondOrderDelta_Volume[1] = secondOrderDelta_Volume[2]
    
    secondOrderDelta_TradeCount[0] = secondOrderDelta_TradeCount[2]
    secondOrderDelta_TradeCount[1] = secondOrderDelta_TradeCount[2]
    
    secondOrderDelta_MakerVolume[0] = secondOrderDelta_MakerVolume[2]
    secondOrderDelta_MakerVolume[1] = secondOrderDelta_MakerVolume[2]
    

    return  secondOrderDelta_Close,secondOrderDelta_Volume,secondOrderDelta_TradeCount,secondOrderDelta_MakerVolume # second order delta
    
def InterUnitPriceDelta_01(rawData):

    PriceDelta = []
    
    temp = []

    for x in rawData:
        temp.append(float(x[3]))

    for x in range(1,len(temp)):
       
        PriceDelta.append( (temp[x]/temp[x-1]) - 1 )

    return PriceDelta # interday Price Delta