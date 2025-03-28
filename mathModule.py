#from asyncio.windows_events import NULL

#from audioop import avg

#from cmath import sqrt

#from ctypes.wintypes import POINT

#from importlib.metadata import metadata

#from msilib import datasizemask

#from tkinter.messagebox import YES

import openpyxl as ox

import json

import requests

import gudhi 

import matplotlib.pyplot as plt

import numpy as np

from scipy.stats import gaussian_kde

import os
import shutil


print("-- init Math Mod --")

#formatted_data = {
#    "Open Time": (x[0] / 1000),               IRRELEVANT
#    "Open": float(x[1]),
#    "High": float(x[2]),
#    "Low": float(x[3]),
#    "Close": float(x[4]),
#    "Volume": float(x[5]),
#    "Close Time": (x[6] / 1000),              IRRELEVANT
#    "Quote Asset Volume": float(x[7]),        IRRELEVANT
#    "Number of Trades": x[8],                
#    "Taker Buy Base Volume": float(x[9]),    
#    "Taker Buy Quote Volume": float(x[10])    IRRELEVANT
#}
## --------- Deduced Values 
##    MakerVolume = (Volume - TakerBuyVolume*2)/2

pointCloud = []

pointCloud_t = []

dataBTC = []
dataETH = []
dataSOL = []

SimilarityMatrix = np.zeros((1000,1000,6))

modelTemplateFolderArd = os.getcwd() + "/Models/ModelTemplate"

xlFileAdr = os.getcwd()+"/ExlData.xlsx"
wb = ox.load_workbook(xlFileAdr) 

metaDataSheet = wb["MetaData"]
sheetBTC = wb["BTC"]
clusterSheet = wb["Clusters"]
prcDataSheet = wb["BTC_ProcessedData"]
clusterMetaSheet = wb["ClusterMeta"]
transitionsSheet = wb["StateTransitions"]



print (metaDataSheet.cell(row = 8,column = 2).value)

##--------------------------Main Data Processing--------##

# Delta XY percent
def DeltaXY_p_(x_, y_):
    return (1-(float(x_)/float(y_)))*100
# Delta XY ratio
def DeltaXY_r_(x_, y_):
    ret = 1-(float(x_)/float(y_))
    return ret
# Moving Average N input
def MovingAverage(data_,days_):
    output = []
    count = 0

    for x in data_:
       # print(x)
        if count >= days_:
            sumValue = 0
            for y in range(days_):
                sumValue += float(data_[count - days_ + y])
            
            output.append(sumValue/days_)
        else:   
           # print("else" + str(count))
            sumValue = 0
            for y in range(count+1): 
              #  print(">" + str(data_[y]))
                sumValue += float(data_[y])
            
            output.append(sumValue/(1+count))
        count += 1
    return output
# Density 
def Density(XArray,YArray):
    xy = np.vstack([XArray, YArray])
    kde = gaussian_kde(xy)

    xmin, xmax = min(XArray), max(XArray)
    ymin, ymax = min(YArray), max(YArray)

    gridXX, gridYY = np.mgrid[xmin:xmax:100j, ymin:ymax:100j]

    positions = np.vstack([gridXX.ravel(), gridYY.ravel()])

    density = kde(positions).reshape(gridXX.shape)

    return gridXX,gridYY,density

# Get Data From API
def ImportRawData(cycleCounts):

        print("getBTC data from API")
        print(cycleCounts)
        params0 = {
            'symbol': 'BTCUSDT',
            'interval': "1d",
            'limit': 500  # max 1000
        }
        lastEndTime = 0
        dataBatch = []        
        
        
        response = requests.get('https://api.binance.com/api/v3/klines', params=params0)
        dataBTC = json.loads(response.content)
        lastEndTime = dataBTC[0][0]

        for x in range(cycleCounts-1):
            params1 = {
                'symbol': 'BTCUSDT',
                'interval': "1d",
                'limit': 500,
                'endTime' : lastEndTime
            }
            response = requests.get('https://api.binance.com/api/v3/klines', params=params1)
            dataBatch = json.loads(response.content)       
            lastEndTime = dataBatch[0][0]
            dataBTC = dataBatch + dataBTC
            print("cycle " + str(x))

        for x in range(dataBTC.__len__()): 
            sheetBTC.cell(row = x+1, column =1).value = dataBTC[x][1] #OPEN
            sheetBTC.cell(row = x+1, column =2).value = dataBTC[x][2] #HIGH
            sheetBTC.cell(row = x+1, column =3).value = dataBTC[x][3] #LOW
            sheetBTC.cell(row = x+1, column =4).value = dataBTC[x][4] #CLOSE
            sheetBTC.cell(row = x+1, column =5).value = dataBTC[x][5] #VOLUME
            sheetBTC.cell(row = x+1, column =6).value = dataBTC[x][8] #TRADE COUNT
            sheetBTC.cell(row = x+1, column =7).value = dataBTC[x][9] #TAKER VOLUME
        
        metaDataSheet.cell(row = 1,column = 2).value = str(dataBTC.__len__()) 
        metaDataSheet.cell(row = 2,column = 2).value = str(lastEndTime)

        print(dataBTC.__len__())
        dataBTC = []

        wb.save(xlFileAdr)        

# Process Data
def ProcessBTCData(maInterval):

    print("ProcessBTCData")

    sheetOutput = wb["BTC_ProcessedData"]

    dataLen  = int(metaDataSheet.cell(row = 1, column = 2).value)

    metaDataSheet.cell(row = 1, column = 4).value = dataLen
    metaDataSheet.cell(row = 1, column = 6).value = maInterval
    dataSet = []
    #get data from excel and put it into an array
    for x in range(dataLen):           
           if  str(sheetBTC.cell(row = x+1,column = 1).value) != "None":

                dataSet.append([
                sheetBTC.cell(row = x+1, column =1).value ,   # open
                sheetBTC.cell(row = x+1, column =2).value ,   # high
                sheetBTC.cell(row = x+1, column =3).value ,   # low
                sheetBTC.cell(row = x+1, column =4).value ,   # close
                sheetBTC.cell(row = x+1, column =5).value ,   # volume
                sheetBTC.cell(row = x+1, column =6).value ,   # trade count
                sheetBTC.cell(row = x+1, column =7).value ])  # taker by base volume

    print("DataSet Len " + str(dataSet))
    priceHist = []
    volHist = []
    countHist = []
    
    for x in dataSet:
        priceHist.append(x[3])
        volHist.append(x[4])
        countHist.append(x[5])

    BTC_MA = MovingAverage(priceHist,maInterval)
    BTC_MAVol = MovingAverage(volHist,maInterval)
    BTC_MATc = MovingAverage(countHist,maInterval)

    BTC_MA50 = MovingAverage(priceHist,50)
    BTC_MA200 = MovingAverage(priceHist,200)

    #compute and output
    count = 1
    mprev200 = BTC_MA200[0]
    mprev50 = BTC_MA50[0]
    for x in dataSet:

        v = DeltaXY_p_(x[0],x[3])

        sheetOutput.cell(row = count, column = 1).value = v
        sheetOutput.cell(row = count, column = 2).value = DeltaXY_p_(x[2],x[1])

        sheetOutput.cell(row = count, column = 3).value = DeltaXY_p_(x[3],BTC_MA[count-1])
        sheetOutput.cell(row = count, column = 4).value = DeltaXY_p_(x[4],BTC_MAVol[count-1])

        makerVol = (float(x[4]) - (float(x[6])*2))/2

        sheetOutput.cell(row = count, column = 5).value = np.log10( abs(float(x[6]))/abs(float(makerVol)))
        sheetOutput.cell(row = count, column = 6).value = DeltaXY_p_(float(x[5]),BTC_MATc[count-1])

        if v > 0:                                                                                      ##    CLOSE > OPEN
            sheetOutput.cell(row = count, column = 7).value = DeltaXY_p_( float(x[3]) , float(x[1]) )  ##        CLOSE TO HIGH
            sheetOutput.cell(row = count, column = 8).value = DeltaXY_p_( float(x[2]) , float(x[0]) )  ##        OPEN TO LOW
        else :                                                                                         ##    Close < Open
            sheetOutput.cell(row = count, column = 7).value = DeltaXY_p_( float(x[2]) , float(x[3]) )  ##        Close to Low
            sheetOutput.cell(row = count, column = 8).value = DeltaXY_p_( float(x[0]) , float(x[1]) )  ##        Open to High

        sheetOutput.cell(row = count, column = 13).value = DeltaXY_p_(BTC_MA50[count-1],BTC_MA200[count-1])
        
        mprev50 = BTC_MA50[count-2]
        mprev200 = BTC_MA200[count-2]
        if count != 1:
            
            s0 = 100*( ( mprev50-BTC_MA50[count-1] ) / float(BTC_MA50[count-1]) )

            s1 = 100*( ( mprev200-BTC_MA200[count-1] ) / float(BTC_MA200[count-1]) )

            sheetOutput.cell( row = count, column = 14).value =         np.rad2deg(np.arctan(s0))                   ## compute slope0

            sheetOutput.cell( row = count, column = 15).value =         np.rad2deg(np.arctan(s1))                 ## compute slope1
            
            sheetOutput.cell( row = count, column = 16).value =  ( np.rad2deg(np.arctan(s0)) ) - ( np.rad2deg(np.arctan(s1)) )          ## Delta slope1 slope0 

            mprev50 = BTC_MA50[count-1]
            
            mprev200 = BTC_MA200[count-1]

        else:

            sheetOutput.cell(row = count, column = 14).value = 1
            
            sheetOutput.cell(row = count, column = 15).value = 1
            
            sheetOutput.cell(row = count, column = 16).value = 1
        

        count += 1
    wb.save(xlFileAdr)

    count += 1       

# Euclidian Distance     (HELPER FUNCTION)
def EuclidianDistance(v,u):
    
    dist = 0

    for x in range(v.__len__()):
        dist += ((v[x] - u[x])*(v[x] - u[x]))

    dist = np.sqrt([dist])[0]
    #print("Euclidian Distance " + str(dist))
    return dist

# Normal Map             (HELPER FUNCTION)
def NormalizePointCloud(data):

    outputData = []

    subLen = data[0].__len__()

    for x in range(data.__len__()):
            outputData.append( [0,]*subLen )

    for axis in range(subLen):

        average = 0;
        S2 = 0
        Sum = 0

        ##------------ Compute Avg ----------##
        
        for x in data:
            average += float(x[axis])
        average = average/data.__len__()
        
        ##---------- Compute Variance -------##        
        
        for x in data:
            Sum += ((x[axis] - average) * (x[axis] - average)) 

        S2 = Sum/data.__len__()
        
        ##--- Compute Standard Deviation ----##
        
        std = np.sqrt([S2])[0]
         
        ##--- Re Normalize Values In Axis ---##
        
        count = 0
        for x in data:
            outputData[count][axis] = float( x[axis] - average )/std
            count += 1
      
    return outputData

# Compute Euclid Data
def ComputeAndSaveEuclidMapping():

    array0 = []
    array1 = []
    array2 = []

    dataSize = metaDataSheet.cell(row = 1,column = 4).value

    sheet = wb["BTC_ProcessedData"]

    if str(dataSize) != "None" and int(dataSize) != 0:
        sheet = wb["BTC_ProcessedData"]
        pointCloud0 = [] #Euclid Distance Total

        pointCloud1 = [] #Euclid Distance Simple

        pointCloud2 = [] #Euclid Distance Betti

        #set point cloud

        for x in range(int(dataSize)):
                 if  str(sheet.cell(row = x+1,column = 1).value) != "None":

                    pointCloud0.append([
                    sheet.cell(row = x+1, column = 1).value , 
                    sheet.cell(row = x+1, column = 2).value ,
                    sheet.cell(row = x+1, column = 3).value ,
                    sheet.cell(row = x+1, column = 4).value ,
                    sheet.cell(row = x+1, column = 5).value ,
                    sheet.cell(row = x+1, column = 6).value ,     
                    sheet.cell(row = x+1, column = 7).value ,
                    sheet.cell(row = x+1, column = 8).value ,
                    sheet.cell(row = x+1, column = 13).value ,
                    sheet.cell(row = x+1, column = 16).value 
                    ])
                    pointCloud1.append([
                    sheet.cell(row = x+1, column = 1).value , 
                    sheet.cell(row = x+1, column = 2).value ,
                    sheet.cell(row = x+1, column = 7).value ,
                    sheet.cell(row = x+1, column = 8).value 
                    ])
                    pointCloud2.append([
                    sheet.cell(row = x+1, column = 10).value , 
                    sheet.cell(row = x+1, column = 11).value ,
                    sheet.cell(row = x+1, column = 12).value ,
                    sheet.cell(row = x+1, column = 17).value ,
                    sheet.cell(row = x+1, column = 18).value ,
                    sheet.cell(row = x+1, column = 19).value     

                    ])

        pointCloud0 = NormalizePointCloud(pointCloud0)
        pointCloud1 = NormalizePointCloud(pointCloud1)
        pointCloud2 = NormalizePointCloud(pointCloud2)
        
        array0.append(0)
        array1.append(0)
        array2.append(0)
        
        sheet.cell(row = 1, column = 9).value = 0

        for x in range(pointCloud0.__len__()):
            if x != 0:
                array0.append( EuclidianDistance(pointCloud0[x],pointCloud0[x-1]) )
                array1.append( EuclidianDistance(pointCloud1[x],pointCloud1[x-1]) )
                array2.append( EuclidianDistance(pointCloud2[x],pointCloud2[x-1]) )
            
                sheet.cell(row = x+1, column = 9).value = array0[x]
                sheet.cell(row = x+1, column = 27).value = array1[x]
                sheet.cell(row = x+1, column = 28).value = array2[x]


        metaDataSheet.cell(row = 2, column = 4).value = str(dataSize)
        wb.save(xlFileAdr)
        print("complete")

#return array0,array1,array2

# Get Sub Data
def GetSubData():

        dataSheet = wb["BTC15min"]
        metaDataSheet = wb["MetaData"]

        btcData = str(metaDataSheet.cell(row = 1, column = 2).value)
       
        print("Get Sub Data")

        print(str(btcData))

        if btcData != "None" and int(btcData) != 0:

            daysBatchOf10Count = int(btcData)/10

            
            print("Fetching " + str(daysBatchOf10Count) + " Batches of 10")

            lastEndTime = 0
            dataBatch = []

            dataSize = 0

            #batch of 10 days worth of 15min interval data
            params = {
                'symbol': 'BTCUSDT',
                'interval': "15m",
                'limit': 960  ,
            } 

            #if str(metaDataSheet.cell(row = 8,column = 2).value) != "None":
            #    print ("meta data valid")
            #    lastEndTime = metaDataSheet.cell(row = 8,column = 2).value
            #    params = {
            #    'symbol': 'BTCUSDT',
            #    'interval': "15m",
            #    'limit': 960  ,
            #    'endTime' : lastEndTime
            #    } 
            #    dataSize = int(metaDataSheet.cell(row = 7,column = 2).value) 
            #         
            #     This is commented out bcs from now on data will be fetched in its totality so no need for getting meta data for "lastEndTime"

            response = requests.get('https://api.binance.com/api/v3/klines', params=params)
            data = json.loads(response.content)
            lastEndTime = data[0][0]

            for x in range(int(daysBatchOf10Count)):
                        
                params = {
                    'symbol': 'BTCUSDT',
                    'interval': "15m",
                    'limit': 960 ,  
                    'endTime' : lastEndTime
                }
                response = requests.get('https://api.binance.com/api/v3/klines', params=params)
                data = json.loads(response.content)
                lastEndTime = data[0][0]
                dataBatch = data + dataBatch
            
            count = 1
            for x in dataBatch:

                dataSheet.cell(row = int(count + int(dataSize)) , column = 1).value = x[4]
                count +=1

            metaDataSheet.cell(row = 4,column = 2).value = lastEndTime 
            metaDataSheet.cell(row = 3,column = 2).value = str(dataBatch.__len__())

            wb.save(xlFileAdr)
        else:
            print ("INVALID META DATA @ ROW 1 COL 2")

# Pre Process SubData
def PreProcessSubData():
        
        print("Pre Process Sub Data")
        
        dataSheet = wb["BTC15min"]

        metaDataSheet = wb["MetaData"]

        dataCount = int(metaDataSheet.cell(row = 3,column = 2).value)

        dataBatch = []

        for x in range(dataCount):

            if str(dataSheet.cell(row = x+1 ,column = 1).value) != "None":
                dataBatch.append(dataSheet.cell(row = x+1 ,column = 1).value)

            else:
                print("============================ UNEXPECTED NULL ROW @ BTC15min ====================")
                print(" row " + str(x))
        
        print("Expeted data : " + str(dataCount))
        print("Obtained data : " + str(dataBatch.__len__()))

        count = 0

        processedData = [] #[0] = m [1] = v [2] = iº

        dataBatch = [float(x) for x in dataBatch]

        minVal = min(dataBatch[:96])
        maxVal = max(dataBatch[:96])


        xPrev = dataBatch[0]
        vPrev = 0
        mPrev = 0

        globalCount = 0

        for x in dataBatch:
            
            v = float((float(x) - float(minVal))/(float(maxVal) - float(minVal)))
            
            d = DeltaXY_p_(x,xPrev)
            xPrev = x
            if count == 0:
                vPrev = v
                mPrev = float(( v-vPrev )/(1/96))

            m = float(( v-vPrev )/(1/96))

            i = 180 + ( - np.arctan(m)*57.2958) + (np.arctan(mPrev)*57.2958 )

            mPrev = m #set this for next iteration
            vPrev = v

            count += 1

            if count >= 96 and int(globalCount + 96) < dataBatch.__len__():
                count = 0
                minVal = min(dataBatch[globalCount : globalCount + 96])
                maxVal = max(dataBatch[globalCount : globalCount + 96])
                print(f"========== New Max {maxVal} NewMin {minVal}")
            if count > 96:
                print("Error")
            processedData.append([m,v,i,d])
            globalCount += 1

        print(processedData.__len__())
        
        count = 1

        for y in processedData:
            
            dataSheet.cell(row = count,column = 2).value = y[0]
            dataSheet.cell(row = count,column = 3).value = y[1]
            dataSheet.cell(row = count,column = 4).value = y[2]
            dataSheet.cell(row = count,column = 5).value = y[3]
            count +=1
        
        metaDataSheet.cell(row = 3,column = 4).value = globalCount

        print("================== SUB DATA PROCESSED ===================")

        wb.save(xlFileAdr)

# Helper Function
def column_stack_variable(*arrays):
    return np.column_stack(arrays)

# BettiNumberDataProcessing
def BettiNumberDataProcessing(varID,dataSheet,outputClumnIDs,outputSheet,dataRows,subSetSize,edgeLen,subSetOverlap): # varID is an aray of excel column refs such as [1, 2, 3] so column 1 2 3 will be taken as variables 
    varCount = varID.__len__()
    macroStructure = []
            # structure = [ x [], avg float, sigma float, norm [] ] 
    bettiNumbersArray = []


    for i in range(varCount):
        macroStructure.append( [[float( dataSheet.cell( row = 1 , column = varID[i] ).value )],0,0,[0]] )
    dataRows-=1
    print(dataRows)
    print("----")
    for x in range(dataRows):
        print("x = "+str(x+2))
        for j in range(varCount):
            #print("varID" + str(varID[j]))
            macroStructure[j][0].append( float( dataSheet.cell( row = x+2 , column = varID[j] ).value ) )
            macroStructure[j][3].append( float(0) )

    for x in range(varID.__len__()):
        macroStructure[x][1] = sum(macroStructure[x][0][0:dataRows])/dataRows
    for x in range(varID.__len__()):
        comp = 0
        for y in range(dataRows):
            comp += (macroStructure[x][0][y] - macroStructure[x][1])*(macroStructure[x][0][y] - macroStructure[x][1])
        macroStructure[x][2] = np.sqrt( [ float(comp)/int(dataRows) ] )[0]
    for x in range(varID.__len__()):
        for y in range(dataRows):
            macroStructure[x][3][y] = float((macroStructure[x][0][y]-macroStructure[x][1])/macroStructure[x][2])


    counter = 0      
    lastPos = 0

    for y in range(dataRows):
              
        if counter >= subSetSize or y == dataRows-1 or (subSetOverlap and y >= subSetSize):
              counter = 0
              print("-Compute-")

              ripsComplex = 0
              if varCount == 3:

                  N1 = macroStructure[0][3][lastPos:y]
                  N2 = macroStructure[1][3][lastPos:y]
                  N3 = macroStructure[2][3][lastPos:y]

                  ripsComplex = gudhi.RipsComplex ( points = np.column_stack((N1,N2,N3)) , max_edge_length=edgeLen )

              if varCount == 4:

                  print("VAR COUNT 4")

                  N1 = macroStructure[0][3][lastPos:y]
                  N2 = macroStructure[1][3][lastPos:y]
                  N3 = macroStructure[2][3][lastPos:y]
                  N4 = macroStructure[3][3][lastPos:y]

                  #points_ = np.column_stack((N1,N2,N3,N4))

                  #print("Data Shape " + str(np.array(points_.shape) ) )


                  ripsComplex = gudhi.RipsComplex ( points = np.column_stack((N1,N2,N3,N4))  , max_edge_length=edgeLen )

              if varCount == 5:

                  N1 = macroStructure[0][3][lastPos:y]
                  N2 = macroStructure[1][3][lastPos:y]
                  N3 = macroStructure[2][3][lastPos:y]
                  N4 = macroStructure[3][3][lastPos:y]
                  N5 = macroStructure[4][3][lastPos:y]


                  ripsComplex = gudhi.RipsComplex ( points = np.column_stack((N1,N2,N3,N4,N5)) , max_edge_length=edgeLen )

              if varCount == 6:

                  N1 = macroStructure[0][3][lastPos:y]
                  N2 = macroStructure[1][3][lastPos:y]
                  N3 = macroStructure[2][3][lastPos:y]
                  N4 = macroStructure[3][3][lastPos:y]
                  N5 = macroStructure[4][3][lastPos:y]
                  N6 = macroStructure[5][3][lastPos:y]

                  ripsComplex = gudhi.RipsComplex ( points = np.column_stack((N1,N2,N3,N4,N5,N6)) , max_edge_length=edgeLen )

              if varCount == 7:

                  N1 = macroStructure[0][3][lastPos:y]
                  N2 = macroStructure[1][3][lastPos:y]
                  N3 = macroStructure[2][3][lastPos:y]
                  N4 = macroStructure[3][3][lastPos:y]
                  N5 = macroStructure[4][3][lastPos:y]
                  N6 = macroStructure[5][3][lastPos:y]
                  N7 = macroStructure[6][3][lastPos:y]

                  ripsComplex = gudhi.RipsComplex ( points = np.column_stack((N1,N2,N3,N4,N5,N6,N7)) , max_edge_length=edgeLen )

              if varCount == 8:

                  N1 = macroStructure[0][3][lastPos:y]
                  N2 = macroStructure[1][3][lastPos:y]
                  N3 = macroStructure[2][3][lastPos:y]
                  N4 = macroStructure[3][3][lastPos:y]
                  N5 = macroStructure[4][3][lastPos:y]
                  N6 = macroStructure[5][3][lastPos:y]
                  N7 = macroStructure[6][3][lastPos:y]
                  N8 = macroStructure[7][3][lastPos:y]

                  ripsComplex = gudhi.RipsComplex ( points = np.column_stack((N1,N2,N3,N4,N5,N6,N7,N8)) , max_edge_length=edgeLen )

              if varCount == 9:

                  N1 = macroStructure[0][3][lastPos:y]
                  N2 = macroStructure[1][3][lastPos:y]
                  N3 = macroStructure[2][3][lastPos:y]
                  N4 = macroStructure[3][3][lastPos:y]
                  N5 = macroStructure[4][3][lastPos:y]
                  N6 = macroStructure[5][3][lastPos:y]
                  N7 = macroStructure[6][3][lastPos:y]
                  N8 = macroStructure[7][3][lastPos:y]
                  N9 = macroStructure[8][3][lastPos:y]

                  ripsComplex = gudhi.RipsComplex ( points = np.column_stack((N1,N2,N3,N4,N5,N6,N7,N8,N9)) , max_edge_length=edgeLen )

              if varCount == 10:

                  N1 = macroStructure[0][3][lastPos:y]
                  N2 = macroStructure[1][3][lastPos:y]
                  N3 = macroStructure[2][3][lastPos:y]
                  N4 = macroStructure[3][3][lastPos:y]
                  N5 = macroStructure[4][3][lastPos:y]
                  N6 = macroStructure[5][3][lastPos:y]
                  N7 = macroStructure[6][3][lastPos:y]
                  N8 = macroStructure[7][3][lastPos:y]
                  N9 = macroStructure[8][3][lastPos:y]
                  N10 = macroStructure[9][3][lastPos:y]

                  ripsComplex = gudhi.RipsComplex ( points = np.column_stack((N1,N2,N3,N4,N5,N6,N7,N8,N9,N10)) , max_edge_length=edgeLen )
                
              if subSetOverlap == True and (y-lastPos) > subSetSize:
                  lastPos = y - subSetSize
              elif subSetOverlap == False:
                  lastPos = y 
              simplexTree = ripsComplex.create_simplex_tree(max_dimension=3)
              print(">2")
              simplexTree.persistence()
              print(">3")
              print(simplexTree.betti_numbers())
              print(">4")
              bettiNumbersArray.append( simplexTree.betti_numbers() )






    count = 1
    for x in bettiNumbersArray:


            outputSheet.cell(column = outputClumnIDs[0],row = count).value = x[0]

            if x.__len__() >= 2:

                outputSheet.cell(column = outputClumnIDs[1],row = count).value = x[1]
            else:
                outputSheet.cell(column = outputClumnIDs[1],row = count).value = 0

            if x.__len__() >= 3:
             
                outputSheet.cell(column = outputClumnIDs[2],row = count).value = x[2]
            else:
                outputSheet.cell(column = outputClumnIDs[2],row = count).value = 0           
            
            if x.__len__() >= 4:
             
                outputSheet.cell(column = outputClumnIDs[3],row = count).value = x[2]
            else:
                outputSheet.cell(column = outputClumnIDs[3],row = count).value = 0

            count += 1

        #metaDataSheet.cell(row = 4, column = 4).value = str(dataRows)
        #metaDataSheet.cell(row = 4, column = 6).value = edgeLen
    wb.save(xlFileAdr)

# Compute Betti Numbers
def ComputeBettiNumbers(edgelen):

        print("================= Compute Betti Numbers =================")
        
        dataSheet2 = wb["BTC_ProcessedData"]
        dataSheet = wb["BTC15min"]
        metaDataSheet = wb["MetaData"]

        dataRows = 0

        if str(metaDataSheet.cell(row = 3, column = 4).value) != "None" and int(metaDataSheet.cell(row = 3, column = 4).value) != 0:
            dataRows = int(metaDataSheet.cell(row = 3, column = 4).value)
        
        #varID,dataSheet,outputClumnIDs,outputSheet,dataRows,subSetSize,edgeLen
        #[2,3,4,5,6,7,8,13,14,15]
        BettiNumberDataProcessing([2,3,4,5,6,7,8,13,14,15],dataSheet2,[17,18,19],dataSheet2,1000,100,1.3,True)

        #bettiNumbersArray = []
        
        ## x = [] , Xsigma = [] , avgX = [] , Xnorm = [] , sumX = []
        
        #X = []
        #Y = []
        #Z = []
        #W = []

        #for x in range(dataRows):
        #     X.append( float(dataSheet.cell(row = x+1,column = 2).value))
        #     Y.append( float(dataSheet.cell(row = x+1,column = 3).value))
        #     Z.append( float(dataSheet.cell(row = x+1,column = 4).value))
        #     W.append( float(dataSheet.cell(row = x+1,column = 5).value))
          
        #count = 0

        #Xsigma = 0
        #Ysigma = 0
        #Zsigma = 0
        #Wsigma = 0

        #globalCount = 0

        #avgX = 0
        #avgY = 0
        #avgZ = 0
        #avgW = 0

        #Xnorm = []
        #Ynorm = []
        #Znorm = []
        #Wnorm = []

        #bettiNumbersArray = []

        #avgX = sum(X[0:96 ])/96 
        #avgY = sum(Y[0:96 ])/96
        #avgZ = sum(Z[0:96 ])/96 
        #avgW = sum(W[0:96 ])/96

        #sumValX = 0
        #sumValY = 0
        #sumValZ = 0
        #sumValW = 0

        #for x in range(96):
        #    sumValX += (X[x] - avgX) * (X[x] - avgX) 
        #    sumValY += (Y[x] - avgY) * (Y[x] - avgY) 
        #    sumValZ += (Z[x] - avgZ) * (Z[x] - avgZ) 
        #    sumValW += (W[x] - avgW) * (W[x] - avgW)

        #Xsigma = np.sqrt( [ float(sumValX/96) ] )[0]
        #Ysigma = np.sqrt( [ float(sumValY/96) ] )[0]
        #Zsigma = np.sqrt( [ float(sumValZ/96) ] )[0]
        #Wsigma = np.sqrt( [ float(sumValW/96) ] )[0]

        #print("Main")
        ### normal data
        #for x in range(X.__len__()):

        #    if count == 95:
        #        print(">Entry " + str(x))

        #        ripsComplex = gudhi.RipsComplex ( points = np.column_stack((Xnorm,Ynorm,Znorm,Wnorm)) , max_edge_length=edgelen )
            
        #        simplexTree = ripsComplex.create_simplex_tree(max_dimension=3)

        #        simplexTree.persistence()

        #        bettiNumbersArray.append( simplexTree.betti_numbers() )


        #    if count >= 96:
        #        print(">Computing Norms " + str(x))
        #        count = 0
                
        #        Xnorm = []
        #        Ynorm = []
        #        Znorm = []
        #        Wnorm = []

        #        avgX = sum(X[globalCount:globalCount + 96 ])/96 
        #        avgY = sum(Y[globalCount:globalCount + 96 ])/96
        #        avgZ = sum(Z[globalCount:globalCount + 96 ])/96
        #        avgW = sum(W[globalCount:globalCount + 96 ])/96

        #        sumValX = 0
        #        sumValY = 0
        #        sumValZ = 0 
        #        sumValW = 0 

        #        for x in range(96):

        #            sumValX += (X[globalCount + x] - avgX) * (X[globalCount + x] - avgX) 
        #            sumValY += (Y[globalCount + x] - avgY) * (Y[globalCount + x] - avgY) 
        #            sumValZ += (Z[globalCount + x] - avgZ) * (Z[globalCount + x] - avgZ) 
        #            sumValW += (W[globalCount + x] - avgW) * (W[globalCount + x] - avgW) 

        #        Xsigma = np.sqrt( [ float(sumValX/96) ] )[0]
        #        Ysigma = np.sqrt( [ float(sumValY/96) ] )[0]
        #        Zsigma = np.sqrt( [ float(sumValZ/96) ] )[0]
        #        Wsigma = np.sqrt( [ float(sumValW/96) ] )[0]

        #    Xnorm.append( float((X[x]-avgX)/Xsigma)  )
        #    Ynorm.append( float((Y[x]-avgY)/Ysigma)  )
        #    Znorm.append( float((Z[x]-avgZ)/Zsigma)  )
        #    Wnorm.append( float((W[x]-avgW)/Wsigma)  )
            
        #    globalCount += 1

        #    count += 1

        #count = 1
        #for x in bettiNumbersArray:

        #    dataSheet.cell(column = 6, row = int(count*96)).value = x[0]
        #    dataSheet2.cell(column = 10,row = count).value = x[0]
        #    if x.__len__() >= 2:
        #        dataSheet.cell(column = 7, row = int(count*96)).value = x[1]
        #        dataSheet2.cell(column = 11,row = count).value = x[1]
        #    else:
        #        dataSheet2.cell(column = 11,row = count).value = 0
        #    if x.__len__() >= 3:
        #        dataSheet.cell(column = 8, row = int(count*96)).value = x[2]
        #        dataSheet2.cell(column = 12,row = count).value = x[2]
        #    else:
        #        dataSheet2.cell(column = 12,row = count).value = 0
        #    count += 1

        #metaDataSheet.cell(row = 4, column = 4).value = str(dataRows)
        #metaDataSheet.cell(row = 4, column = 6).value = edgelen

        print("================= Topology Calculation Completed =================")

# vector Mean
def VectorMean(v,u):
    
    retVector = []

    print("----VectorMean----")

    for x in range(v.__len__()):
        print(v[x])
    print("--------")

    for x in range(u.__len__()):
        print(u[x])


    for x in range(v.__len__()):
        retVector.append( float( (v[x] + u[x]) / 2) )

    return retVector

# Compute Float Mean
def ComputeFloatMean(numbersArray):
    retVal = 0
    sumV = sum(numbersArray)
    retVal = sumV / numbersArray.__len__()
    return retVal

# Compute Mean
def ComputeMean(vectorArray):
    retVal = []
    sumArray = []
    axis = vectorArray[0].__len__()
    for x in range(axis):
        retVal.append(0)
    for x in range(vectorArray.__len__()):
        sumArray.clear()
        for y in range(axis):
           retVal[y] += vectorArray[x][y]
    for y in range(axis):
           retVal[y] /= axis
    return retVal

def LoadModelData(modelName):
      print("Load Model Data")
      content = ""


      file_path = os.getcwd() + "/Models/" + modelName + "/dataColumns_ID.txt"
      with open(file_path, 'w') as file:
          content = file.read()
          file.close()
      result0 = content.split(',')

      file_path = os.getcwd() + "/Models/" +str(modelName) +"/macro_Clusters_Mean_Vectors.txt"
      with open(file_path, 'r') as file:
         content = file.read()
         file.close()
      
      result1 = []
      firstParse = content.split('][')
      firstParse[0] = firstParse[0].lstrip('[')
      firstParse[-1] = firstParse[-1].rstrip(']')

      for x in firstParse:
          result1.append ( x.split(',') )
          
      file_path = os.getcwd() + "/Models/" +str(modelName) +"/macro_Clusters_Transitions.txt"
      with open(file_path, 'r') as file:
         content = file.read()
         file.close()

      result2 = []

      firstParse = content.split('|')

      for x in firstParse:
          x = x.rstrip(']')
          x = x.lstrip('[')
          array = x.split('],[')
          result2.append([])
          for y in array:
              subArray = y.split(',')
              result2[-1].append(subArray)


      file_path = os.getcwd() + "/Models/" +str(modelName) +"/sub_Clusters.txt"
      with open(file_path, 'r') as file:
         content = file.read()
         file.close()
      
      result3 = []

      firstParse = content.split('][')
      firstParse[0] = firstParse[0].lstrip('[')
      firstParse[-1] = firstParse[-1].rstrip(']')

      for x in firstParse:
          array0 = x.split('|')
          array1 = array0[1].split(',') # vector position data from data Set : [ start Position , end Position ]
          array2 = array0[0].split(',') # vector data : [x,y,z,w,n,m,i,j,k,...]
          result3.append((array2,array1))
          

      print(result0.__len__()) ## List [ List[ float ] ] 
      print("-----------------------------------")
      print(result1.__len__()) ## List [ List[ float ] ] 
      print("-----------------------------------")
      print(result2.__len__()) ## List [ List[ float ] ]
      print("-----------------------------------")
      print(result3.__len__()) ## List [ Tuple( List[ float ] , List[ int ] ) ]
      
      return result0,result1,result2,result3

 # ComputeClusters   
def ComputeClusters(dataColsArray,predictionDataColumn,startCount,endCount,threshold,recomputeThreshold,modelName):

    subClusterUniqueAverage = [] ## for each sub cluster ID start ID end there is a corresponding average of the 'predictionDataColumn' which has to be stored in an array 

    macroCluster_subCluster_ID_Log = [] 

    macroCluster_UniqueAverage = []

    macroCluster_MinMax = []

    #macroCluster_CoefficientOfVariation = []
    #macroCluster_Variance = []
    #macroCluster_STD = []

    print("Checking if model exists...")

    if  os.path.exists(os.getcwd() +"/Models/" +  str(modelName)) == False:
        print("Model Does Not Exist --- Creating New Model ---")
        shutil.copytree(modelTemplateFolderArd,os.getcwd() +"/Models/" +  str(modelName))

    else:
        print("Model Exists")
    print("ComputeClusters")

    axisCount = dataColsArray.__len__()

    dataStructMain = []

    ## ==========================  GET DATA FROM EXCEL FILE TO AN ARRAY -> dataStructMain ============================================== ##

    for x in range(endCount-startCount):
        dataStructMain.append([])
        for y in range(axisCount):

            dataStructMain[x].append(float(prcDataSheet.cell(row = startCount + x, column = dataColsArray[y]).value))
    
    #copyARRAY = dataStructMain.copy() 

    # Normalize Data
    dataStructMain = NormalizePointCloud(dataStructMain)

    #for x in range(dataStructMain.__len__()):
    #    print(dataStructMain[x])
    #    print(copyARRAY[x])
    #    print("---------------------------")

    ## ================================================== SUB CLUSTERS ================================================================= ##

    ## Give value To cluster Mean Array, which will be used as a ref array for clustering, this part is trivial
    clusterMean = [] # contains the mean for each cluster

    for x in range(axisCount):
        clusterMean.append( dataStructMain[0][x] )

    ## Compute Clustering Map which turns the large data set into a set of micro clusters of about 2-4 data units in size

    clusterMap = [] #contains the  start end index

    clusterStart = 0

    for x in range(endCount-startCount-1):
        
        if (float ( EuclidianDistance( clusterMean,dataStructMain[x] )) < float(threshold) ):   ## if euclidina distance is within threshold update mean 
            clusterMean = VectorMean(clusterMean,dataStructMain[x])
        else: ## if distance from previous set to current data vector is greater than threshold, append prev set to data and star a new set at X
            clusterMap.append( (clusterStart,x) )
            clusterMean = []
            for y in range(axisCount):
                clusterMean.append(dataStructMain[x][y])
            clusterStart = x


    ## from clusterMap Compute The Mean 
    ClusterMeanMap = [] # contains the mean and the start end index

    # Cluster map stroes a tuple with a start and end position so here we get that data and create an array
    #  that stores the vector mean of each group/cluster
    for x in range(clusterMap.__len__()):
        
        #print(  clusterMap[x]  )
        #print(  dataStructMain[ clusterMap[x][0] : clusterMap[x][1] ]  )
        
        ClusterMeanMap.append(   ComputeMean( dataStructMain[ clusterMap[x][0] : int(clusterMap[x][1]) ] )   )
    
    ## set unique value sub cluster 

    uniColArray = []

    for x in range(startCount, endCount+1):
        uniColArray.append(prcDataSheet.cell(row = x, column = predictionDataColumn).value)

    for x in range(clusterMap.__len__()):
        sumValue = 0
        count = 0
        print(clusterMap[x][0])
        print(clusterMap[x][1])
        for y in range(clusterMap[x][0],clusterMap[x][1]):
            sumValue += float(uniColArray[y])
            count += 1
        subClusterUniqueAverage.append(float(sumValue/count))

    ## ----------------------DEPRECATED------------------------- ##
    ## Here we print to excel the data we have for the cluster start end position and the cluster Mean value Vector for each cluster 
    #for x in range(ClusterMeanMap.__len__()):
    #    for y in range(axisCount) :            
    #        clusterSheet.cell(row = x+1,column = y+1).value = str(ClusterMeanMap[x][y])
    #    clusterSheet.cell(row = x+1,column = axisCount+2).value =  str( clusterMap[x][0] )
    #    clusterSheet.cell(row = x+1,column = axisCount+3).value =  str( clusterMap[x][1] ) 
    ## ------------------------------------------------------------ ##

    ## ================================================== SIM MATRIX   ================================================================= ##

    ## simetric matrix that computes the Euclid distance between all clusters , this is then used to find 
    #clusters that belong to the same MACRO CLUSTER

    simMatrix  = [[0 for _ in range(ClusterMeanMap.__len__())] for _ in range(ClusterMeanMap.__len__())]

    for x in range(ClusterMeanMap.__len__()):
        for y in range(ClusterMeanMap.__len__()):
            simMatrix[x][y] = (EuclidianDistance(ClusterMeanMap[x],ClusterMeanMap[y]))
            #clusterMetaSheet.cell(row = x+2,column = y +2).value = simMatrix[x][y]

    ## ================================================== MACRO CLUSTERS ================================================================== ##

    ## Find Unique clusters / MACRO CLUSTERS
    
    ## Buckets = Clusters

    buckets = [[] for _ in range(ClusterMeanMap.__len__())]
    filledBuckets = 1
    buckets[0].append(0) ## bucket 0 allways has cluster A as default 
   
    ## first itteration find values for bucket 0 other than value A

    
    ## fill bucket[0] with values sub threshold 
    for x in range(ClusterMeanMap.__len__()):
         if simMatrix[0][x] < recomputeThreshold and simMatrix[0][x] != 0:
             buckets[0].append(x)
              
    ## for each value assign it to an existing bucket or create a new bucket and fill it with compatible values
    for y in range(ClusterMeanMap.__len__()):
         #print("Y = " + str(y))
         matchFound = False
         
         for x in range(filledBuckets):
           if matchFound == False:
          
             for z in range(buckets[x].__len__()):
                 if buckets[x][z] == y:
                     #print("match " + str(buckets[x][z]) + " Found @ Bucket " + str(x))
                     matchFound = True

         if matchFound == False:


                 buckets[filledBuckets].append(y)
                 filledBuckets +=1
                 #print("Creating New Bucket for : " + str(y))
                 for x in range(ClusterMeanMap.__len__() - y ):
                      if simMatrix[y][x+y] < recomputeThreshold and simMatrix[y][x+y] != 0 :
                          buckets[filledBuckets].append(x+y)
                          #print("       adding value to new bucket : " + str(x+y))
    
    ## First step completed however buckets now have many repeat values

    #for x in range(filledBuckets):
    #    for y in range(buckets[x].__len__()):
    #        clusterSheet.cell(row = x+1 , column = 15+y).value = str(buckets[x][y])

    ##---------------------------------- Fase 2 --------------------------------------------------------------------##

    ##     Compute Cluster Mean, for each bucket compute the vector mean of the values it contains
    ##     Based on Bucket Means re-assign bucket values according to euclidian distance to the new Bucket means
    
    bucketMeans_Array = [ [] for _ in range(buckets.__len__())]

    exclusions = []     ## Exclusions are values that did not fit into any average (this shouldnt happen but in theory it can, so measures are taken)

    new_Bucket_Array = [[] for _ in range(buckets.__len__())]

    macroCluster_subCluster_ID_Log = [[] for _ in range(buckets.__len__())]

    #compute means

    exclusionCount = 0
    inclusionCount = 0

    for x in range(buckets.__len__()):

          meanArray = []
          IsNull = True

          for y in range(buckets[x].__len__()):
              
              IsNull = False
              meanArray.append( ClusterMeanMap[ buckets[x][y] ] )

          if IsNull == True:
              bucketMeans_Array[x] = [0 for _ in range(ClusterMeanMap[0].__len__())]
              #print( "BUCKET is NULL > " + str(x) )        
          else:
              bucketMeans_Array[x] = ComputeMean(meanArray)

    print("Finding Best Fit")
    
    # find best fit
    for x in range(ClusterMeanMap.__len__()):
        
        print("Eval - " + str(x))
        bestFit = 1000000
        slot = -1

        for y in range(bucketMeans_Array.__len__()):

            if EuclidianDistance(bucketMeans_Array[y],ClusterMeanMap[x]) < bestFit and EuclidianDistance(bucketMeans_Array[y],ClusterMeanMap[x]) < recomputeThreshold:
                bestFit = EuclidianDistance(bucketMeans_Array[y],ClusterMeanMap[x]) 
                slot = y
                print("New Best Fit @" + str(y))
        
        if slot != -1:
            print("Best Fit @ Bucket " + str(slot))
            new_Bucket_Array[slot].append(x)

            macroCluster_subCluster_ID_Log[slot].append(x)

            inclusionCount += 1
        else:
            print("No Fit Found")
            exclusions.append(x)
            exclusionCount += 1
    
    ## ---------------------------------------  Fase 3 Computing Transitions ------------------------------------------ ##
    nullCounter = 0
    for x in range(macroCluster_subCluster_ID_Log.__len__()):
        if  macroCluster_subCluster_ID_Log[x].__len__() == 0:
            nullCounter += 1

    for x in range(nullCounter):
        macroCluster_subCluster_ID_Log.remove([])

    print("Computing Transitions")

    bucketArray = []
   
    #remove nulls
    for x in range(new_Bucket_Array.__len__()):
        if new_Bucket_Array[x].__len__() != 0:
            bucketArray.append(new_Bucket_Array[x])

    for x in range(len(exclusions)):
        bucketArray.append([exclusions[x]])
        macroCluster_subCluster_ID_Log.append([exclusions[x]])

    #for x in range(bucketArray.__len__()):
    #    for y in range(bucketArray[x].__len__()):
    #        transitionsSheet.cell(row = 1+x, column = bucketArray.__len__()+2+y).value = str(bucketArray[x][y])
  
    transitionMatrix = [ [ 0 for _ in range(len(bucketArray)) ]  for _ in range(len(bucketArray)) ]
    
    print("-----Cycle-----")
    
    for x in range(len(bucketArray)):
        print(" Bucket "+ str(x))
        for y in range(len(bucketArray[x])):
            #search for value
            p = -1
           
            value = bucketArray[x][y] 

            found = False

            for n in range(len(bucketArray)):
                if found:
                    break
                else:
                    for m in range(len(bucketArray[n])):
                        if int(bucketArray[n][m]) == int(value+1):
                            print("Bucket " + str(n) + " is a transition for Bucket " + str(x))
                            found = True
                            p = n
                            
                            break
            if found :
                transitionMatrix[x][p] += 1

    #for x in range(transitionMatrix.__len__()):
    #    for y in range(transitionMatrix[x].__len__()):
    #        transitionsSheet.cell(row = 1+x, column = 1+y).value = int(transitionMatrix[x][y])
    
    #Process Cluster Transition Display

    clusterTransitionArray = []

    for x in range(transitionMatrix.__len__()):

        totalTransitions = 0
        endPointClusters = []

        for y in range(transitionMatrix[x].__len__()):

            if int(transitionMatrix[x][y]) != 0:

                totalTransitions += int( transitionMatrix[x][y] ) 
                endPointClusters.append( [ y , (transitionMatrix[x][y]) ] )   # store the endpoind cluster and the number of transitions
       
        for z in range( len( endPointClusters ) ):

            endPointClusters[z][1] = 100*float(endPointClusters[z][1]/totalTransitions)

        clusterTransitionArray.append(endPointClusters)
    
    print(" - - - - - Cluster Transition Array - - - - - ")

    #for x in clusterTransitionArray:

    #    print(x)

    #    print("--------------------")

    #print("Transition Matrix Len " + str(transitionMatrix.__len__()))

    #count = 0
    #c = 0
    #for x in range(clusterTransitionArray.__len__()):
        
    #    if count > clusterTransitionArray.__len__()-exclusionCount:
    #        print("Exclusion " + str(exclusions[c]))
    #        transitionsSheet.cell ( row =  1 + x  ,  column =  2 + transitionMatrix.__len__() ).value = str( ClusterMeanMap[exclusions[c]] )
    #        c +=1            
    #    else:
    #        transitionsSheet.cell ( row =  1 + x  ,  column =  2 + transitionMatrix.__len__() ).value = str( bucketMeans_Array[x] )
        
    #    count +=1
    #    for y in range(clusterTransitionArray[x].__len__()):
    #        transitionsSheet.cell ( row =  1 + x  ,  column =  3 + transitionMatrix.__len__()  + y ).value = str( clusterTransitionArray[x][y] )
    
    #print("Inclusions " + str(int(clusterTransitionArray.__len__()-exclusionCount)) + "     Exclusions " + str(exclusionCount) + "      Count " + str(count)  )
      


    ## ----------------------------- Save Sub Cluster Data ------------------------------ ##

    file_path =  os.getcwd() + "/Models/" + str(modelName) + "/sub_Clusters.txt"

    with open(file_path, 'w') as file:

         for x in range(ClusterMeanMap.__len__()):
             vector = ""
             for y in range(axisCount):
                 vector += str(ClusterMeanMap[x][y])+","
             file.write("[" + vector + "|" + str(clusterMap[x][0]) + "," + str(clusterMap[x][1]) + "]")
         file.close()

    ## ------------------------------Save Column ID Data---------------------------------- ##    
    
    file_path = os.getcwd() + "/Models/" + modelName + "/dataColumns_ID.txt"
    with open(file_path, 'w') as file:
        value = ""    
        for x in dataColsArray:
            value += str(x) + ","
        value.strip(',')
        file.write(value)
        file.close()
    ## ----------------------------- Save  Cluster Data --------------------------------- ##

    file_path =  os.getcwd() + "/Models/" + str(modelName) + "/macro_Clusters_Transitions.txt"
    with open(file_path, 'w') as file:

        for x in range(clusterTransitionArray.__len__()):

             array = ""

             array += str(clusterTransitionArray[x][0])

             for y in range(1,clusterTransitionArray[x].__len__()):

                    array +=  "," + str( clusterTransitionArray[x][y] )

             file.write(array + "|")
        file.close()

    file_path =  os.getcwd() + "/Models/" + str(modelName) + "/macro_Clusters_Mean_Vectors.txt"
    with open(file_path, 'w') as file:

            count = 0

            c = 0

            for x in range(clusterTransitionArray.__len__()):
        
                if count > clusterTransitionArray.__len__()-exclusionCount:
                    
                    file.write( str( ClusterMeanMap[exclusions[c]] ) )
                   
                    c +=1         
                
                else:
                   
                    file.write( str(bucketMeans_Array[x]) )                     
                count +=1

            file.close()
    
     ## ---------------------------------------------------------------------------------- ##     
    

    ## Compute Unique average values and min max values
    for x in range(macroCluster_subCluster_ID_Log.__len__()):
        uniAvg = 0
        maxVal = subClusterUniqueAverage[ macroCluster_subCluster_ID_Log[x][0] ]
        minVal = subClusterUniqueAverage[ macroCluster_subCluster_ID_Log[x][0] ]

        for y in range(macroCluster_subCluster_ID_Log[x].__len__()):
            uniAvg += subClusterUniqueAverage[ macroCluster_subCluster_ID_Log[x][y] ]
            
            if subClusterUniqueAverage[ macroCluster_subCluster_ID_Log[x][y] ] > maxVal:
                maxVal = subClusterUniqueAverage[ macroCluster_subCluster_ID_Log[x][y] ]
            
            if subClusterUniqueAverage[ macroCluster_subCluster_ID_Log[x][y] ] < minVal:
                minVal = subClusterUniqueAverage[ macroCluster_subCluster_ID_Log[x][y] ]



        macroCluster_UniqueAverage.append(float(uniAvg/macroCluster_subCluster_ID_Log[x].__len__()))
        macroCluster_MinMax.append( (minVal, maxVal) )
    
    
    print("-------------- Macro Cluster Unqiue Average --------------------")
    count = 0
    for x in macroCluster_UniqueAverage:
        print("Cluster Predicted Average Shift : " + str(x))
        print("min Shift : " + str(macroCluster_MinMax[count][0]))
        print("max Shift : " + str(macroCluster_MinMax[count][1]))
        count += 1
    
    print("Saving...")
    # save
    wb.save(xlFileAdr)
    print("complete")



##--------------------------Graphs---------------------##

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

#read excel files
def readExcelFile(xid,yid,zid):
    lst = []
    sheet = wb["BTC_ProcessedData"]
    for row in sheet.iter_rows(values_only=True):
        
        lst.append( ( row[xid],row[yid],row[zid] ) )
        
    return lst
#plt3d
def plt3d(lst):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    x_vals = [point[0] for point in lst]
    y_vals = [point[1] for point in lst]
    z_vals = [point[2] for point in lst]

    ax.scatter(x_vals, y_vals, z_vals, c='b', s = 0.1, marker='o')

    ax.set_xlabel('X ')
    ax.set_ylabel('Y ')
    ax.set_zlabel('Z ')

    plt.show()

#lst =readExcelFile(6,7,8)
#plt3d(lst)

# Get Data From API
def GetDataFromAPI(getBTC,getETH,getSOL,saveToExcel,cycleCounts,timeFrame):

    global dataBTC

    if getBTC == True:
        print("getBTC data from API")
        print(timeFrame)
        params0 = {
            'symbol': 'BTCUSDT',
            'interval': timeFrame,
            'limit': 1000  # max 1000
        }
        lastEndTime = 0
        dataBatch = []        
        
        if cycleCounts > 1:
            response = requests.get('https://api.binance.com/api/v3/klines', params=params0)
            dataBTC = json.loads(response.content)
            lastEndTime = dataBTC[0][0]
            for x in range(cycleCounts-1):
                params1 = {
                    'symbol': 'BTCUSDT',
                    'interval': timeFrame,
                    'limit': 1000,
                    'endTime' : lastEndTime
                }
                response = requests.get('https://api.binance.com/api/v3/klines', params=params1)
                dataBatch = json.loads(response.content)       
                lastEndTime = dataBatch[0][0]
                dataBTC = dataBatch + dataBTC
                print(dataBTC.__len__())
 
        else:
            response = requests.get('https://api.binance.com/api/v3/klines', params=params0)
            dataBTC = json.loads(response.content)
            print(dataBTC.__len__())

    if getETH == True:

        params0 = {
            'symbol': 'ETHUSDT',
            'interval': '1d',
            'limit': 1000  # max 1000
        }
        lastEndTime = 0
        dataBatch = []
        
        
        if cycleCounts > 1:
            response = requests.get('https://api.binance.com/api/v3/klines', params=params0)
            dataETH= json.loads(response.content)
            lastEndTime = dataETH[0][0]
            for x in range(cycleCounts-1):
                params1 = {
                    'symbol': 'ETHUSDT',
                    'interval': '1d',
                    'limit': 1000,
                    'endTime' : lastEndTime
                }
                response = requests.get('https://api.binance.com/api/v3/klines', params=params1)
                dataBatch = json.loads(response.content)       
                lastEndTime = dataBatch[0][0]
                dataETH = dataBatch + dataETH
        
        else:
            response = requests.get('https://api.binance.com/api/v3/klines', params=params0)
            dataETH = json.loads(response.content)
    
    if getSOL == True:
        
        params0 = {
            'symbol': 'SOLUSDT',
            'interval': '1d',
            'limit': 1000  # max 1000
        }
        lastEndTime = 0
        dataBatch = []
        
        
        if cycleCounts > 1:
            response = requests.get('https://api.binance.com/api/v3/klines', params=params0)
            dataSOL = json.loads(response.content)
            lastEndTime = dataSOL[0][0]
            for x in range(cycleCounts-1):
                params1 = {
                    'symbol': 'SOLUSDT',
                    'interval': '1d',
                    'limit': 1000,
                    'endTime' : lastEndTime
                }
                response = requests.get('https://api.binance.com/api/v3/klines', params=params1)
                dataBatch = json.loads(response.content)       
                lastEndTime = dataBatch[0][0]
                dataSOL = dataBatch + dataSOL
        
        else:
            response = requests.get('https://api.binance.com/api/v3/klines', params=params0)
            dataSOL = json.loads(response.content)
    
    if saveToExcel == True:
        xlFileAdr = "C:/Users/bruklaner/Desktop/MarketTDA/ExlData.xlsx"

        wb = ox.load_workbook(xlFileAdr)

        sheetBTC = wb["BTC"]
        sheetETH = wb["ETH"]
        sheetSOL = wb["SOL"]

        if getBTC == True:
            for x in range(dataBTC.__len__()): 
                sheetBTC.cell(row = x+1, column =1).value = dataBTC[x][1] 
                sheetBTC.cell(row = x+1, column =2).value = dataBTC[x][2] 
                sheetBTC.cell(row = x+1, column =3).value = dataBTC[x][3] 
                sheetBTC.cell(row = x+1, column =4).value = dataBTC[x][4] 
                sheetBTC.cell(row = x+1, column =5).value = dataBTC[x][5] 
                sheetBTC.cell(row = x+1, column =6).value = dataBTC[x][8] 
                sheetBTC.cell(row = x+1, column =7).value = dataBTC[x][9]

        if getETH == True:
            for x in range(dataETH.__len__()): 
                sheetETH.cell(row = x+1, column =1).value = dataETH[x][1] 
                sheetETH.cell(row = x+1, column =2).value = dataETH[x][2] 
                sheetETH.cell(row = x+1, column =3).value = dataETH[x][3] 
                sheetETH.cell(row = x+1, column =4).value = dataETH[x][4] 
                sheetETH.cell(row = x+1, column =5).value = dataETH[x][5] 
                sheetETH.cell(row = x+1, column =6).value = dataETH[x][8] 
                sheetETH.cell(row = x+1, column =7).value = dataETH[x][9]
        if getSOL == True:
            for x in range(dataSOL.__len__()): 
                sheetSOL.cell(row = x+1, column =1).value = dataSOL[x][1] 
                sheetSOL.cell(row = x+1, column =2).value = dataSOL[x][2] 
                sheetSOL.cell(row = x+1, column =3).value = dataSOL[x][3] 
                sheetSOL.cell(row = x+1, column =4).value = dataSOL[x][4] 
                sheetSOL.cell(row = x+1, column =5).value = dataSOL[x][5] 
                sheetSOL.cell(row = x+1, column =6).value = dataSOL[x][8] 
                sheetSOL.cell(row = x+1, column =7).value = dataSOL[x][9]
            
        wb.save(xlFileAdr)        
        print(dataBTC.__len__())
# Get Data From Excel
def GetDataFromExcel(getBTC,getETH,getSOL):
     
    xlFileAdr = "C:/Users/bruklaner/Desktop/MarketTDA/ExlData.xlsx"

    wb = ox.load_workbook(xlFileAdr)

    sheetBTC = wb["BTC"]
    sheetETH = wb["ETH"]
    sheetSOL = wb["SOL"]
   
    global dataBTC
    global dataETH 
    global dataSOL 

    dataBTC = []
    dataETH = []
    dataSOL = []

    if getBTC == True:
        for x in range(sheetBTC.max_row):
            
             if  str(sheetBTC.cell(row = x+1,column = 1).value) != "None":
                dataBTC.append([ 
                0 ,
                sheetBTC.cell(row = x+1, column =1).value , 
                sheetBTC.cell(row = x+1, column =2).value , 
                sheetBTC.cell(row = x+1, column =3).value , 
                sheetBTC.cell(row = x+1, column =4).value , 
                sheetBTC.cell(row = x+1, column =5).value , 
                0,
                0,
                sheetBTC.cell(row = x+1, column =6).value , 
                sheetBTC.cell(row = x+1, column =7).value ])
    
    if getETH == True:
            
        for x in range(sheetETH.max_row): 
             if str(sheetETH.cell(row = x+1,column = 1).value) != "None":
                dataETH.append([ 
                0,
                sheetETH.cell(row = x+1, column =1).value , 
                sheetETH.cell(row = x+1, column =2).value , 
                sheetETH.cell(row = x+1, column =3).value , 
                sheetETH.cell(row = x+1, column =4).value , 
                sheetETH.cell(row = x+1, column =5).value , 
                0,
                0,
                sheetETH.cell(row = x+1, column =6).value , 
                sheetETH.cell(row = x+1, column =7).value ])        

    if getSOL == True:
            
        for x in range(sheetSOL.max_row): 
             if str(sheetSOL.cell(row = x+1,column = 1).value) != "None":
                dataSOL.append([ 
                0,
                sheetSOL.cell(row = x+1, column =1).value , 
                sheetSOL.cell(row = x+1, column =2).value , 
                sheetSOL.cell(row = x+1, column =3).value , 
                sheetSOL.cell(row = x+1, column =4).value , 
                sheetSOL.cell(row = x+1, column =5).value , 
                0,
                0,
                sheetSOL.cell(row = x+1, column =6).value , 
                sheetSOL.cell(row = x+1, column =7).value ])

# Compute Data
def ComputeData(PlotLinReg,PlotDensity,Min,Max,DOCp,DHLp,DMAp,MVAp,TMR,NTMAp):    

    print("Compute")
    
    if Min == "":
        Min = 0

    if Max == "":
        Max = 100

    print(Min)
    print(Max)

    print(PlotLinReg)
    print(PlotDensity)

    plt.clf()
    global dataBTC

    vMin = (float(Min)/100)*dataBTC.__len__()
    vMax = (float(Max)/100)*dataBTC.__len__()

    print(dataBTC.__len__())
    timeArray = []

    for x in range(dataBTC.__len__()):
        timeArray.append(x)
        #if x < vMin:
        #    pass
        #elif x > vMax:
        #    pass


    #Compute   Delta(OpenClose)% x Delta(HighLow)%  
     
    #Compute   DeltaMovingAverage% x Delta(OpenClose)%
    #Compute   DeltaMovingAverage% x Delta(HighLow)%  
    
    #Compute   MovingVolumeAverage% x Delta(OpenClose)%
    #Compute   MovingVolumeAverage% x Delta(HighLow)%
    #Compute   MovingVolumeAverage% x DeltaMovingAverage%
    
    #Compute   TakersToMakersRatio X Delta(OpenClose)%
    #Compute   TakersToMakersRatio X Delta(HighLow)%
    #Compute   TakersToMakersRatio X DeltaMovingAverage%
    #Compute   TakersToMakersRatio X DeltaMovingVolumeAverage%
   
    #Compute   NumberOfTradesToNumberOfTradeMovingAverage% X Delta(OpenClose)%
    #Compute   NumberOfTradesToNumberOfTradeMovingAverage% X Delta(HighLow)%
    #Compute   NumberOfTradesToNumberOfTradeMovingAverage% X DeltaMovingAverage%
    #Compute   NumberOfTradesToNumberOfTradeMovingAverage% X DeltaMovingVolumeAverage%
    #Compute   NumberOfTradesToNumberOfTradeMovingAverage% X TakersMakerRatio
    
    ## REPLACE WITH A FOR LOOP ITERATION OVER A SYMETRIC MATRIX IF TOO MANY INDICATORS ARE ADDED 

    X  = []
    Y  = []  
    Z  = []  
    W  = []
    W1 = []
    W2 = []

    count = 0
    priceHist = []
    volHist = []
    countHist = []
    
    for x in dataBTC:
        priceHist.append(x[4])
        volHist.append(x[5])
        countHist.append(x[8])

    BTC_MA = MovingAverage(priceHist,100)
    BTC_MAVol = MovingAverage(volHist,100)
    BTC_MATc = MovingAverage(countHist,100)
    
    
    #priceHist = []
    #volHist = []
    #countHist = []
    
    #for x in dataETH:
    #    priceHist.append(x[4])
    #    volHist.append(x[5])
    #    countHist.append(x[8])

    #    count+=1

    #ETH_MA = []
    #ETH_MAVol = []
    #ETH_MATc = []

    #priceHist = []
    #volHist = []
    #countHist = []
    
    #for x in dataSOL:
    #    priceHist.append(x[4])
    #    volHist.append(x[5])
    #    countHist.append(x[8])

    #    count+=1

    #SOL_MA = []
    #SOL_MAVol = []
    #SOL_MATc = []

    for x in dataBTC: 
        
        deltaOpenClose = DeltaXY_p_(x[4],x[1])
        deltaHighLow = DeltaXY_p_(x[3],x[2])
        deltaMAClose = DeltaXY_p_(x[4],BTC_MA[count])
        deltaMAVVol = DeltaXY_p_(x[5],BTC_MAVol[count])
        
        makerVol = (float(x[5]) - (float(x[9])*2))/2
        takerMakerRatio = np.log10( abs(float(x[9]))/abs(float(makerVol)))

        deltaTradeCountMA = DeltaXY_p_(float(x[8]),BTC_MATc[count])

        if count > vMin and count < vMax :
            X.append(deltaOpenClose)
            Y.append(deltaHighLow)
            Z.append(deltaMAClose)
            W.append(deltaMAVVol)
            W1.append(takerMakerRatio)
            W2.append(deltaTradeCountMA)            
        
        else:
            X.append(0)
            Y.append(0)
            Z.append(0)
            W.append(0)
            W1.append(0)
            W2.append(0)            


        count += 1

    #for x in dataETH: 

    #    deltaOpenClose = DeltaXY_p_(x[4],x[1])
    #    deltaHighLow = DeltaXY_p_(x[3],x[2])
    #    deltaMAClose = DeltaXY_p_(x[4],ETH_MA[count])
    #    deltaMAVVol = DeltaXY_p_(x[5],ETH_MAVol[count])
        
    #    makerVol = (float(x[5]) - float(x[9])*2)/2
    #    takerMakerRatio = float(x[9])/float(makerVol)

    #    deltaTradeCountMA = DeltaXY_p_(float(x[8]),ETH_MATc[count])

    #    X.append(deltaOpenClose)
    #    Y.append(deltaHighLow)
    #    Z.append(deltaMAClose)
    #    W.append(deltaMAVVol)
    #    W1.append(takerMakerRatio)
    #    W2.append(deltaTradeCountMA)

    #    count += 1    

    #for x in dataSOL: 

    #    deltaOpenClose = DeltaXY_p_(x[4],x[1])
    #    deltaHighLow = DeltaXY_p_(x[3],x[2])
    #    deltaMAClose = DeltaXY_p_(x[4],SOL_MA[count])
    #    deltaMAVVol = DeltaXY_p_(x[5],SOL_MAVol[count])
        
    #    makerVol = (float(x[5]) - float(x[9])*2)/2
    #    takerMakerRatio = float(x[9])/float(makerVol)

    #    deltaTradeCountMA = DeltaXY_p_(float(x[8]),SOL_MATc[count])

    #    X.append(deltaOpenClose)
    #    Y.append(deltaHighLow)
    #    Z.append(deltaMAClose)
    #    W.append(deltaMAVVol)
    #    W1.append(takerMakerRatio)
    #    W2.append(deltaTradeCountMA)

    #    count += 1

    plotCount = 1
    plotRowCount = 3
    plotColCount = 5



    if DOCp == True and DHLp == True:
        
        if PlotDensity:
            xx,yy,density = Density(X,Y)
            plt.subplot(plotRowCount,plotColCount,plotCount)
            plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
            plt.colorbar()

        else:            
            plt.subplot(plotRowCount,plotColCount,plotCount)
            plt.scatter(X,Y, c=timeArray, cmap='plasma',s = 1)
            #plt.xlim(-25, 50)   
            #plt.ylim(-10, 50) 

        plt.xlabel("Delta Open Close %")
        plt.ylabel("Delta High Low %")

        if PlotLinReg:
            slope, intercept = np.polyfit(X, Y, 1)  
            y_pred = []
            for x in X:
                y_pred.append(slope * x + intercept)
            plt.subplot(plotRowCount,plotColCount,plotCount)
            plt.plot(X, y_pred, color='red')

        plotCount += 1

    if DMAp == True:
        if DOCp == True:
            
            if PlotDensity:
                xx,yy,density = Density(X,Z)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
                plt.colorbar()
            else:
                
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.scatter(X,Z, c=timeArray, cmap='plasma',s = 1)
                plt.xlim(-20, 40)   
                plt.ylim(-125, 50) 

            plt.xlabel("DOC%")
            plt.ylabel("DMA%")

            if PlotLinReg:
                slope, intercept = np.polyfit(X, Z, 1)  
                y_pred = []
                for x in X:
                    y_pred.append(slope * x + intercept)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.plot(X, y_pred, color='red')
         

           
            plotCount += 1
        if DHLp == True:
            if PlotDensity:
                xx,yy,density = Density(Y,Z)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
                plt.colorbar()
            else:
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.scatter(Y,Z,c=timeArray, cmap='plasma',s = 1)
                plt.xlim(0, 40)   
                plt.ylim(-125, 50) 

            plt.xlabel("DHL%")
            plt.ylabel("DMA%")

            if PlotLinReg:
                slope, intercept = np.polyfit(Y, Z, 1)  
                y_pred = []
                for x in Y:
                    y_pred.append(slope * x + intercept)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.plot(Y, y_pred, color='red')



            plotCount += 1
  
    if MVAp == True:
        if DOCp == True:
            if PlotDensity:
                xx,yy,density = Density(X,W)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
                plt.colorbar()
            else:
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.scatter(X,W,c=timeArray, cmap='plasma',s = 1)
                plt.xlim(-20, 40)   
                plt.ylim(-600, 100) 
            plt.xlabel("DOC%")
            plt.ylabel("DMVA%")

            if PlotLinReg:
                slope, intercept = np.polyfit(X, W, 1)  
                y_pred = []
                for x in X:
                    y_pred.append(slope * x + intercept)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.plot(X, y_pred, color='red')



            plotCount += 1

        if DHLp == True:
            if PlotDensity:
                xx,yy,density = Density(Y,W)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
                plt.colorbar()
            else:
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.scatter(Y,W,c=timeArray, cmap='plasma',s = 1)
                plt.xlim(0, 50)   
                plt.ylim(-600, 100) 
            plt.xlabel("DHL%")
            plt.ylabel("DMVA%")

            if PlotLinReg:
                slope, intercept = np.polyfit(Y, W, 1)  
                y_pred = []
                for x in Y:
                    y_pred.append(slope * x + intercept)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.plot(Y, y_pred, color='red')



            plotCount += 1

        if DMAp == True:
            if PlotDensity:
                xx,yy,density = Density(Z,W)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
                plt.colorbar()
            else:
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.scatter(Z,W,c=timeArray, cmap='plasma',s = 1)
                plt.xlim(-150, 50)   
                plt.ylim(-600, 100) 
            plt.xlabel("DMA%")
            plt.ylabel("DMVA%")

            if PlotLinReg:
                slope, intercept = np.polyfit(Z, W, 1)  
                y_pred = []
                for x in Z:
                    y_pred.append(slope * x + intercept)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.plot(Z, y_pred, color='red')



            plotCount += 1

    if TMR == True:
        if DOCp == True:
            if PlotDensity:
                xx,yy,density = Density(X,W1)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
                plt.colorbar()
            else:
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.scatter(X,W1,c=timeArray, cmap='plasma',s = 1)
                plt.xlim(-20, 40)   
                plt.ylim(0, 5) 
         
            plt.xlabel("DOC%")
            plt.ylabel("TMR")

            if PlotLinReg:
                slope, intercept = np.polyfit(X, W1, 1)  
                y_pred = []
                for x in X:
                    y_pred.append(slope * x + intercept)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.plot(X, y_pred, color='red')



            plotCount += 1
        if DHLp == True:

            if PlotDensity:
                xx,yy,density = Density(Y,W1)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
                plt.colorbar()
            else:
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.scatter(Y,W1,c=timeArray, cmap='plasma',s = 1)
                plt.xlim(-20, 50)   
                plt.ylim(0, 5) 
            plt.xlabel("DHL%")
            plt.ylabel("TMR")

            if PlotLinReg:
                slope, intercept = np.polyfit(Y, W1, 1)  
                y_pred = []
                for x in Y:
                    y_pred.append(slope * x + intercept)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.plot(Y, y_pred, color='red')



            plotCount += 1
        if DMAp == True:
            if PlotDensity:
                xx,yy,density = Density(Z,W1)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
                plt.colorbar()
            else:
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.scatter(Z,W1,c=timeArray, cmap='plasma',s = 1)
                plt.xlim(-150, 50)   
                plt.ylim(0, 5) 
            plt.xlabel("DMA%")
            plt.ylabel("TMR")

            if PlotLinReg:
                slope, intercept = np.polyfit(Z, W1, 1)  
                y_pred = []
                for x in Z:
                    y_pred.append(slope * x + intercept)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.plot(Z, y_pred, color='red')



            plotCount += 1
        if MVAp == True:
            if PlotDensity:
                xx,yy,density = Density(W,W1)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
                plt.colorbar()
            else:
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.scatter(W,W1,c=timeArray, cmap='plasma',s = 1)
                plt.xlim(-700, 100)   
                plt.ylim(0, 5) 

            plt.xlabel("DMVA%")
            plt.ylabel("TMR")

            if PlotLinReg:
                slope, intercept = np.polyfit(W, W1, 1)  
                y_pred = []
                for x in W:
                    y_pred.append(slope * x + intercept)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.plot(W, y_pred, color='red')



            plotCount += 1

    if NTMAp == True:
        if DOCp == True:
            if PlotDensity:
                xx,yy,density = Density(X,W2)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
                plt.colorbar()
            else:
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.scatter(X,W2,c=timeArray, cmap='plasma',s = 1)
                plt.xlim(-20, 40)   
                plt.ylim(-500, 100)

            plt.xlabel("DOC%")
            plt.ylabel("NTMA%")

            if PlotLinReg:
                slope, intercept = np.polyfit(X, W2, 1)  
                y_pred = []
                for x in X:
                    y_pred.append(slope * x + intercept)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.plot(X, y_pred, color='red')

 

            plotCount += 1
        if DHLp == True:
            if PlotDensity:
                xx,yy,density = Density(Y,W2)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
                plt.colorbar()
            else:
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.scatter(Y,W2,c=timeArray, cmap='plasma',s = 1)
                plt.xlim(-20, 50)   
                plt.ylim(-500, 100) 

            plt.xlabel("DHL%")
            plt.ylabel("NTMA%")

            if PlotLinReg:
                slope, intercept = np.polyfit(Y, W2, 1)  
                y_pred = []
                for x in Y:
                    y_pred.append(slope * x + intercept)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.plot(Y, y_pred, color='red')

            plotCount += 1

        if DMAp == True:
            if PlotDensity:
                xx,yy,density = Density(Z,W2)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
                plt.colorbar()
            else:
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.scatter(Z,W2,c=timeArray, cmap='plasma',s = 1)
                plt.xlim(-150, 50)   
                plt.ylim(-500, 100) 

            plt.xlabel("DMA%")
            plt.ylabel("NTMA%")

            if PlotLinReg:
                slope, intercept = np.polyfit(Z, W2, 1)  
                y_pred = []
                for x in Z:
                    y_pred.append(slope * x + intercept)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.plot(Z, y_pred, color='red')

            plotCount += 1

        if MVAp == True:
            if PlotDensity:
                xx,yy,density = Density(W,W2)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
                plt.colorbar()
            else:
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.scatter(W,W2,c=timeArray, cmap='plasma',s = 1)
                plt.xlim(-650, 100)   
                plt.ylim(-500, 100) 

            plt.xlabel("DMVA%")
            plt.ylabel("NTMA%")

            if PlotLinReg:
                slope, intercept = np.polyfit(W, W2, 1)  
                y_pred = []
                for x in W:
                    y_pred.append(slope * x + intercept)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.plot(W, y_pred, color='red')

            plotCount += 1

        if TMR == True:    
            if PlotDensity:
                xx,yy,density = Density(W1,W2)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.pcolormesh(xx, yy, density, shading='auto', cmap='plasma')
                plt.colorbar()
            else:
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.scatter(W1,W2,c=timeArray, cmap='plasma',s = 1)
                plt.xlim(0, 5)   
                plt.ylim(-500, 100) 

            plt.xlabel("TMR")
            plt.ylabel("NTMA%")

            if PlotLinReg:
                slope, intercept = np.polyfit(W1, W2, 1)  
                y_pred = []
                for x in W1:
                    y_pred.append(slope * x + intercept)
                plt.subplot(plotRowCount,plotColCount,plotCount)
                plt.plot(W1, y_pred, color='red')

            plotCount += 1

    plt.show()
# Plot Euclid Mapping
def PlotEuclidMap(MA,Min, Max,axis0Mod,axis1Mod,axis2Mod,axis3Mod,axis4Mod,axis5Mod):
     
     if Min == "":
        Min = 0

     if Max == "":
        Max = 100
     plt.clf()
     global dataBTC

     count = 0
     priceHist = []
     volHist = []
     countHist = []
    
     for x in dataBTC:
         priceHist.append(x[4])
         volHist.append(x[5])
         countHist.append(x[8])

     BTC_MA = MovingAverage(priceHist,int(MA))
     BTC_MAVol = MovingAverage(volHist,int(MA))
     BTC_MATc = MovingAverage(countHist,int(MA))

     pointCloud = []
     XAxis = []
     count2 = 0
     for x in dataBTC: 
        
        if count > int(Min) and count < int(Max) :
            deltaOpenClose = DeltaXY_p_(x[4],x[1])
            deltaHighLow = DeltaXY_p_(x[3],x[2])
            deltaMAClose = DeltaXY_p_(x[4],BTC_MA[count])
            deltaMAVVol = DeltaXY_p_(x[5],BTC_MAVol[count])
        
            makerVol = (float(x[5]) - (float(x[9])*2))/2
            takerMakerRatio = np.log10( abs(float(x[9]))/abs(float(makerVol)))

            deltaTradeCountMA = DeltaXY_p_(float(x[8]),BTC_MATc[count])
            pointCloud.append([deltaOpenClose,deltaHighLow,deltaMAClose,deltaMAVVol,takerMakerRatio,deltaTradeCountMA])         
            XAxis.append(count2)
            count2 += 1

        count += 1

     print("point Cloud Size " + str(pointCloud.__len__()))
     normalMap = NormalMapping(pointCloud)
     print("normal Map Size " + str(normalMap.__len__()))
     Map = EuclidMapping(normalMap,axis0Mod,axis1Mod,axis2Mod,axis3Mod,axis4Mod,axis5Mod)
     Map.append(0)
     print("Map Size " + str(Map.__len__()))
     print(XAxis.__len__())
     plt.plot(XAxis,Map)
     plt.show()
# Compute Acumulation Charts
def ComputeAcumulation(ClassSize,MA,Min,Max):
     
     if Min == "":
         Min = 0

     if Max == "":
         Max = 100

     plt.clf()
     global dataBTC

     count = 0
     priceHist = []
     volHist = []
     countHist = []
    
     for x in dataBTC:
         priceHist.append(x[4])
         volHist.append(x[5])
         countHist.append(x[8])

     BTC_MA = MovingAverage(priceHist,int(MA))
     BTC_MAVol = MovingAverage(volHist,int(MA))
     BTC_MATc = MovingAverage(countHist,int(MA))

     X = []
     Y = []
     Z = []
     W1 = []
     W2 = []
     W3 = []

     XAxis  =[]
     count2 = 0

     for x in dataBTC: 
        
        if count > int(Min) and count < int(Max) :

            deltaOpenClose = DeltaXY_p_(x[4],x[1])
            deltaHighLow = DeltaXY_p_(x[3],x[2])
            deltaMAClose = DeltaXY_p_(x[4],BTC_MA[count])
            deltaMAVVol = DeltaXY_p_(x[5],BTC_MAVol[count])
            
            makerVol = (float(x[5]) - (float(x[9])*2))/2
            takerMakerRatio = np.log10( abs(float(x[9]))/abs(float(makerVol)))

            deltaTradeCountMA = DeltaXY_p_(float(x[8]),BTC_MATc[count])
            
            X.append(deltaOpenClose)         
            Y.append(deltaHighLow) 
            Z.append(deltaMAClose)             
            W1.append(deltaMAVVol) 
            W2.append(takerMakerRatio) 
            W3.append(deltaTradeCountMA) 
            XAxis.append(count2)
            count2 += 1

        count += 1


     plt.subplot(3,2,1)
     plt.scatter(XAxis,X,s=1)

     plt.subplot(3,2,2)
     plt.scatter(XAxis,Y,s=1)

     plt.subplot(3,2,3)
     plt.scatter(XAxis,Z,s=1)

     plt.subplot(3,2,4)
     plt.scatter(XAxis,W1,s=1)

     plt.subplot(3,2,5)
     plt.scatter(XAxis,W2,s=1)

     plt.subplot(3,2,6)
     plt.scatter(XAxis,W3,s=1)

     plt.show()

##----------------------------------------------------##
