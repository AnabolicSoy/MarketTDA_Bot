import uiHandler as uih

import dataSourceHandler as dsh
import dataProcessingModule as dpm
import clusterAnalysisModule as cam

import TopologyModule as tpm

import NeuralNetModule as nnm

import os

import sqlite3 as sql
import openpyxl as opx

import numpy as np

import matplotlib.pyplot as plt

def AddData():
    
    print("ImportData --- Start")
    
    days = int(str(dropdown_Amount.get()).rstrip(" days"))
    interval = str(dropdown_TimeInterval.get())

    if interval == "all":
        dsh.ImportRawData(days,'1d',True) 
        dsh.ImportRawData(days,'1h',True) 
        dsh.ImportRawData(days,'15m',True) 
   
    else:
        dsh.ImportRawData(days,interval,True) 
   
    UpdateUI()
    
    print("ImportData --- End") #Add Data


def ImportAllData():

    dsh.DeleteLibrary_SQL("rawData_1d_s")
    dsh.DeleteLibrary_SQL("rawData_1h_s")
    dsh.DeleteLibrary_SQL("rawData_15m_s")

    print("Import and Clear Data --- Start")
    


    dsh.ImportRawData(int(str(dropdown_Amount.get()).rstrip(" days")),'1d',True) 
    dsh.ImportRawData(int(str(dropdown_Amount.get()).rstrip(" days")),'1h',True) 
    dsh.ImportRawData(int(str(dropdown_Amount.get()).rstrip(" days")),'15m',True) 
    
    UpdateUI()
    
    print("Import and Clear Data --- End") #Import All Data



def ProcessAllData():

    dsh.DeleteLibrary_SQL("proc_Ord0_Data_1d_s")
    dsh.DeleteLibrary_SQL("proc_Ord0_Data_1h_s")
    dsh.DeleteLibrary_SQL("proc_Ord0_Data_15m_s")
    
    dsh.DeleteLibrary_SQL("proc_Ord1_Data_1d_s")
    dsh.DeleteLibrary_SQL("proc_Ord1_Data_1h_s")
    dsh.DeleteLibrary_SQL("proc_Ord1_Data_15m_s")
    
    dsh.DeleteLibrary_SQL("secondOrderDelta_1d_s")
    dsh.DeleteLibrary_SQL("secondOrderDelta_1h_s")
    dsh.DeleteLibrary_SQL("secondOrderDelta_15m_s")
    
    dsh.DeleteLibrary_SQL("operatorAnalysis_1d_s")
    dsh.DeleteLibrary_SQL("operatorAnalysis_1h_s")
    dsh.DeleteLibrary_SQL("operatorAnalysis_15m_s")
    
    dsh.DeleteLibrary_SQL("nestedVertexComputation_1h_15min_s")

    print("ProcessAllData --- Start")


    ##----------------------------------------- 1d ------------------------------------------------------------##

    temp_1d_0 = []
    temp_1d_1 = []
    temp_1d_2 = []
    temp_1d_3 = []
    
    print("Stop 1 ")

    A,B,C,D,E,F,G,H,I,J,K,L,M,N,O,P = dpm.ZeroOrderIndicators_1d( dsh.GetDataArray_SQL_AllCols("rawData_1d_s") )

    for x in range(len(A)):

        temp_1d_0.append(  [ A[x],B[x],C[x],D[x],E[x],F[x],G[x],H[x],I[x],J[x],K[x],L[x],M[x],N[x],O[x],P[x] ] )

    dsh.AddData2DArray_SQL("proc_Ord0_Data_1d_s",temp_1d_0)
    print("Stop 2 ")
    F0,F1,F2,F3,F4,F5,F6 = dpm.FirstOrderIndicators( dsh.GetDataArray_SQL_AllCols("rawData_1d_s"),A,B,C,D,E )

    for x in range(len(F0)):

        temp_1d_1.append(  [ F0[x],F1[x],F2[x],F3[x],F4[x],F5[x],F6[x] ] )

    dsh.AddData2DArray_SQL("proc_Ord1_Data_1d_s",temp_1d_1)
    print("Stop 3 ")
    S0,S1,S2,S3 = dpm.secondOrderDelta( dsh.GetDataArray_SQL_AllCols("rawData_1d_s") )

    for x in range(len(S0)):

        temp_1d_2.append(  [ S0[x],S1[x],S2[x],S3[x] ]      )

    dsh.AddData2DArray_SQL("secondOrderDelta_1d_s",temp_1d_2)
    print("Stop 4 ")
    O0,O1,O2 = dpm.operatorAnalysis( dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_1d_s") , F0  , F1,'1d')
    print(len(O0))
    print(len(O1))
    print(len(O2))
    for x in range(len(O0)):

        temp_1d_3.append(  [ O0[x][0][0],O1[x][0][0],O2[x][0][0] ]  )

    print(temp_1d_3)
    dsh.AddData2DArray_SQL("operatorAnalysis_1d_s",temp_1d_3)

    print("Stop 5 ")


    ##----------------------------------------- 1h ------------------------------------------------------------##


    temp_1h_0 = []
    temp_1h_1 = []
    temp_1h_2 = []
    temp_1h_3 = []


    A,B,C,D,E,F,G,H,I,J = dpm.ZeroOrderIndicators_1h( dsh.GetDataArray_SQL_AllCols("rawData_1h_s") )
    print(" size A " + str(len(A)))
    for x in range(len(A)):

        temp_1h_0.append(  [ A[x],B[x],C[x],D[x],E[x],F[x],G[x],H[x],I[x],J[x] ]  )

    dsh.AddData2DArray_SQL("proc_Ord0_Data_1h_s",temp_1h_0)    
    
    F0,F1,F2,F3,F4,F5,F6 = dpm.FirstOrderIndicators( dsh.GetDataArray_SQL_AllCols("rawData_1h_s"),A,B,C,D,E )
    print(" size F0 " + str(len(F0)))
    for x in range(len(F0)):

        temp_1h_1.append(  [ F0[x],F1[x],F2[x],F3[x],F4[x],F5[x],F6[x]         ]  ) 

    dsh.AddData2DArray_SQL("proc_Ord1_Data_1h_s",temp_1h_1)  

    S0,S1,S2,S3 = dpm.secondOrderDelta( dsh.GetDataArray_SQL_AllCols("rawData_1h_s") )
    print(" size S0" + str(len(S0)))
    for x in range(len(S0)):

        temp_1h_2.append(  [ S0[x],S1[x],S2[x],S3[x]                           ]  )

    dsh.AddData2DArray_SQL("secondOrderDelta_1h_s",temp_1h_2)  

    O0,O1,O2 = dpm.operatorAnalysis( dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_1h_s") , F0  , F1,'1h')
    print(" size O0 " + str(len(O0)))
    for x in range(len(O0)):
    
        temp_1h_3.append(  [ O0[x][0][0],O1[x][0][0],O2[x][0][0]                                 ]  )

    dsh.AddData2DArray_SQL("operatorAnalysis_1h_s",temp_1h_3) 
    
    ##----------------------------------------- 15m ------------------------------------------------------------##
     
    temp_15m_0 = []
    temp_15m_1 = []
    temp_15m_2 = []
    temp_15m_3 = []

    A,B,C,D,E,F,G,H = dpm.ZeroOrderIndicators_15m( dsh.GetDataArray_SQL_AllCols("rawData_15m_s") )

    for x in range(len(A)):

        temp_15m_0.append(  [ A[x],B[x],C[x],D[x],E[x],F[x],G[x],H[x]    ]  )
    
    dsh.AddData2DArray_SQL("proc_Ord0_Data_15m_s",temp_15m_0)

    F0,F1,F2,F3,F4,F5,F6 = dpm.FirstOrderIndicators( dsh.GetDataArray_SQL_AllCols("rawData_15m_s"),A,B,C,D,E )

    for x in range(len(F0)):
    
        temp_15m_1.append(  [ F0[x],F1[x],F2[x],F3[x],F4[x],F5[x],F6[x]  ]  )    

    dsh.AddData2DArray_SQL("proc_Ord1_Data_15m_s",temp_15m_1)

    S0,S1,S2,S3 = dpm.secondOrderDelta( dsh.GetDataArray_SQL_AllCols("rawData_15m_s") )

    for x in range(len(S0)):
    
        temp_15m_2.append(  [ S0[x],S1[x],S2[x],S3[x]                    ]  )

    dsh.AddData2DArray_SQL("secondOrderDelta_15m_s",temp_15m_2)

    O0,O1,O2 = dpm.operatorAnalysis( dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_15m_s") , F0  , F1,'15m')
    
    for x in range(len(O0)):
    
        temp_15m_3.append(  [ O0[x][0][0],O1[x][0][0],O2[x][0][0]                                 ]  )

    dsh.AddData2DArray_SQL("operatorAnalysis_15m_s",temp_15m_3)

    ##------------------------------------------------1h-15m---------------------------------------------------------##
    temp_1h_4 = []

    R1,R2, R3 = dpm.nestedVertexComputation_1h_to_15m( dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_1h_s") , dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_15m_s") )

    for x in range(len(R1)):        
    
        temp_1h_4.append(  [ R1[x],R2[x],R3[x]                                 ]  )

    dsh.AddData2DArray_SQL("nestedVertexComputation_1h_15min_s",temp_1h_4)

    print(" len R1 " + str(len(R1)))
    ##------------------------------------------------1h-15m---------------------------------------------------------##

    UpdateUI()

    print("ProcessAllData --- End") # Process All Data

def PrintProcData():

    data = dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_1d_s")

    print(data)

    if len(data) == 0:
        print(" No Data")
    else:
        print(" Data rows : " + str(len(data)) + " ||  data cols : " + str(len(data[0])) ) # Print Proc Data



def PrintRawData():

    data = dsh.GetDataArray_SQL_AllCols("rawData_1d_s")

    print(data)

    if len(data) == 0:
        print(" No Data ")
    else:
        print(" Data rows : " + str(len(data)) + " ||  data cols : " + str(len(data[0])) ) # Print Raw Data




def PrintMetaData():
    print(dropdown_TimeInterval.get())
    #print(dsh.GetDataArray_SQL_AllCols("rawData_1d_meta"))


def UpdateUI():
    
    # FOR EACH TIME INTERVAL

    # get raw data total 
    # get processed data total
    # compute delta
    
    # Display DELTA


    
    pass

#dsh.ExcelDataDebug(dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_1d"))

def DebugFunc_1():
    
    retVal_1,retVal_2,deltaArray = dpm.nestedVertexComputation_1h_to_15m( dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_1h_s") , dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_15m_s") )
    print(retVal_1)
    datalen = np.arange(len(retVal_1))

    boolArray = []
    for x in range(len(retVal_1)):

        boolArray.append(False)
    
        if deltaArray[x] > 0:
            boolArray[x] = True


    ar1 = []
    ar2 = []
    count0 = 0
    count1 = 0

    for x in range(len(retVal_1)):
        if boolArray[x] == False:
            count0 += 1
            
        else:
            count1 += 1

        ar1.append(count0)
        ar2.append(count1)
    
        
        
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(['red','blue'])

    #plt.plot( datalen,np.array(ar1), c = 'red' )  

    #plt.plot( datalen,np.array(ar2), c = 'blue')  

    #plt.scatter( datalen, np.array(deltaArray) , c = boolArray , cmap = cmap , s = 5 )
    
    fig, axs = plt.subplots(nrows=2, ncols=1)

    axs[0].scatter( datalen, np.array(retVal_1) , s = 5 )
    axs[1].scatter( datalen, np.array(retVal_2) , s = 5 )

    plt.show()


def DebugFunc_2():

       print(" === DebugFunc_2 ")

       #output  = dpm.tradeCountAnomalyDetector( dsh.GetDataArray_SQL_AllCols("rawData_1d_s") )

       #datalen = np.arange(len(output))

       #plt.plot( datalen,np.array(output), c = 'red' )  

       #plt.show()

       print(" === ZeroOrderIndicators_1h ")

       A,B,C,D,E,*ignore = dpm.ZeroOrderIndicators_1h( dsh.GetDataArray_SQL_AllCols("rawData_1h_s") )

       print(" === FirstOrderIndicators ")

       avgVolPerTrade, priceChangePerTrade,ignore,ignore,ignore,ignore,ignore, = dpm.FirstOrderIndicators(dsh.GetDataArray_SQL_AllCols("rawData_1h_s") , A , B , C, D, E )
      
       print(" === GetDataArray_SQL_AllCols ")
       
       output_1,output_2,output_3 = dpm.operatorAnalysis( dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_1h_s") , avgVolPerTrade  , priceChangePerTrade , '1h' )
     
       #print(" ---------------------------------------- ")
       
       #print(output_1)
       #print(" ---------------------------------------- ")
       
       #print(output_2)
       #print(" ---------------------------------------- ")

       #print(output_3)
       #print(" ---------------------------------------- ")

       pastPriceDelta   = dpm.InterUnitPriceDelta_01(dsh.GetDataArray_SQL_AllCols("rawData_1h_s"))
       
       X = []
       Z = []
       M = []

       for x in range(len(output_1)):
           X.append(float(output_1[x][0][0])) 

       for x in range(len(output_2)):
           Z.append(float(output_2[x][0][0])) 

       for x in range(len(output_3)):
           M.append(float(output_3[x][0][0]))

       print(" ------------------- Autocorrelation --------------------- ")
       
       print( " autocorrelation price delta : " + str( dpm.computeCov(pastPriceDelta[:-1],pastPriceDelta[1:],True) ) )

       print(" ------------------- Correlation Past --------------------- ")
      
       print( " operator 1 : " + str( dpm.computeCov(X[:-1],pastPriceDelta,True) ) )

       print( " operator 2 : " + str( dpm.computeCov(Z[:-1],pastPriceDelta,True) ) )
       
       print( " operator 3 : " + str( dpm.computeCov(M[:-1],pastPriceDelta,True) ) )


def DebugFunc_3():

    print("---------------------------------------")
    #testSet_X = [ 1,2,3,4,5,6,7,8,9,10]

    #testSet_Y = [ -0.2,0.1,-0.1,0.1,-0.1,0.1,0.1,-0.2,0.2,0.1 ]

    #testSet_Y_shifted = [ x*10 for x in testSet_Y]

    #testSet_Y_shifted = [ x+10 for x in testSet_Y]

    #print("original = " + str(testSet_Y))
    #print("shifted  = " + str(testSet_Y_shifted))

    #print( "original output " + str( dpm.computeCov(testSet_X,testSet_Y,True) ) )

    #print( "shifted output  "  + str( dpm.computeCov(testSet_X,testSet_Y_shifted,True) ) )

    secondOrderDelta_Close,secondOrderDelta_Volume,secondOrderDelta_TradeCount,secondOrderDelta_MakerVolume = dpm.secondOrderDelta(dsh.GetDataArray_SQL_AllCols("rawData_1h_s"))
      
    secondOrderDelta_Close.remove(secondOrderDelta_Close[0]) 
    secondOrderDelta_Volume.remove(secondOrderDelta_Volume[0]) 
    secondOrderDelta_TradeCount.remove(secondOrderDelta_TradeCount[0]) 
    secondOrderDelta_MakerVolume.remove(secondOrderDelta_MakerVolume[0]) 

    
    datalen = np.arange(len(secondOrderDelta_MakerVolume))

    fig, axs = plt.subplots(nrows=4, ncols=1)

    axs[0].plot( datalen, np.array(secondOrderDelta_Close) )
    axs[1].plot( datalen, np.array(secondOrderDelta_Volume) )
    axs[2].plot( datalen, np.array(secondOrderDelta_MakerVolume) )
    axs[3].plot( datalen, np.array(secondOrderDelta_TradeCount)  )

    plt.show()



if __name__ == "__main__":

    rootUI, lb_lastUpdate, lb_rawCount, lb_processedCount, dropdown_TimeInterval , dropdown_Amount = uih.createUI(ImportAllData,ProcessAllData,AddData,PrintMetaData,PrintProcData,PrintRawData,DebugFunc_1,DebugFunc_2,DebugFunc_3)

    baseAdress = os.getcwd()

    print(baseAdress)

    dataBase = sql.connect(baseAdress + '/SQLite/mainData')

    UpdateUI()

    print("-- running UI main Loop --")
    rootUI.mainloop()
