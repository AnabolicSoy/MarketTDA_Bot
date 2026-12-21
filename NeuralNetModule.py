from ast import match_case
import tensorflow as tf
from tensorflow import keras
from keras import layers
import numpy as np
import dataSourceHandler as dsh
import os 
from keras import optimizers

# name                  : model name in stored file
# neuronStructure_Array : Nx1 array, for n in N, n = neuron count per compute layer
# actFunc               : neuron activation Function 
# errorType             : quadratic,linear etc.
# modelTimeInterval     : '1d' '1h' '15m' , where the data is sourced from in the dsm module
# dataType_Array        : [R,P0,P1,S,O,N,B,W1,W2] || this will determine the size of the input layer, array with IDs for data sourcing from the dsm module
# regressionMod         : [0,inf]                 || this will also determine the size of the input layer, how many days of data are fed to the input layer, { value = 1 => [n-1] input -> [n] output } { value = 2 => [n-2][n-1] input -> [n] output }
# outputIndex_Array     : the output type is an array of IDs that map to the SQL table of proc_Ord0_Data_ , from which n values are selected as outputs 
# optimization_         : optimization functions
#loss_                  : loss functions 	
#MSE	squared error (default regression)
#MAE	absolute error (robust to outliers)
#Huber	mix of MSE + MAE (often best for finance)


fileAdress = os.getcwd() + '/NN/'


# creates model folder 
# model folder contians 
# > Meta Data : model settings ( neuronStructure_Array,actFunc,modelTimeInerval,dataType_Array,regressionMod,outputIndex_Array,optimizer_,loss_,learningRate) , .txt
# > InputSet  : np array in binary format
# > OutputSet : np array in binary format
# > Model Weights and structure : .keras               

def CreateNewModel(name,neuronStructure_Array,actFunc,modelTimeInerval,dataType_Array,regressionMod,outputIndex_Array,optimizer_,loss_,learningRate):
   
    ##----------------------------------------------- Set Domain ------------------------------------------##
    
    print(" --- Create New Model --- ")

    if os.path.exists(fileAdress + str(name)):
        print(" Neural Net Name already exists")
        return 

    modelFolderPath = fileAdress + str(name)

    os.mkdir( modelFolderPath )

    with open( modelFolderPath + "/metaData.txt", "w") as f:

       f.write("neuronStructure_Array : " + str(neuronStructure_Array) + '\n')
       f.write("actFunc               : " + str(actFunc)               + '\n')
       f.write("modelTimeInerval      : " + str(modelTimeInerval)      + '\n')
       f.write("dataType_Array        : " + str(dataType_Array)        + '\n')
       f.write("regressionMod         : " + str(regressionMod)         + '\n')
       f.write("outputIndex_Array     : " + str(outputIndex_Array)     + '\n')
       f.write("optimizer_            : " + str(optimizer_)            + '\n')
       f.write("loss_                 : " + str(loss_)                 + '\n')
       f.write("learningRate          : " + str(learningRate)          + '\n')

    ##----------------------------------------------- Set Input -------------------------------------------##

    dataSet = []
    
    usedDataSets = 0

    for x in dataType_Array:
         print(" > " + str(x))
         match(x):
            case 'R': 
                dataSet.append( dsh.GetDataArray_SQL_AllCols('rawData_'+modelTimeInerval+'_s') ) 
                usedDataSets += 1
            case 'P0':
                dataSet.append( dsh.GetDataArray_SQL_AllCols('proc_Ord0_Data_'+modelTimeInerval+'_s') )    
                usedDataSets += 1
            case 'P1':
                dataSet.append( dsh.GetDataArray_SQL_AllCols('proc_Ord1_Data_'+modelTimeInerval+'_s') ) 
                usedDataSets += 1
            case 'S':
                dataSet.append( dsh.GetDataArray_SQL_AllCols('secondOrderDelta_'+modelTimeInerval+'_s') ) 
                usedDataSets += 1
            case 'O':
                dataSet.append( dsh.GetDataArray_SQL_AllCols('operatorAnalysis_'+modelTimeInerval+'_s') ) 
                usedDataSets += 1
            case 'N':
                if modelTimeInerval == '1h':
                    dataSet.append(  dsh.GetDataArray_SQL_AllCols('nestedVertexComputation_1h_15min_s') )
                    usedDataSets += 1
            case 'B':
                print("Not Implemented B")
            case 'W1':
                print("Not Implemented W1")
            case 'W2':
                print("Not Implemented W2")

    dataLength = len(dataSet[0])

    for x in range(len(dataSet)):

        if dataLength != len(dataSet[x]):
            print(" ERROR : LENGTH MISSMATCH FOR DATA SETS")
            return 0

    InputStructure = []

    for x in range( regressionMod ,dataLength-1):      ## Main Iterator, cycles dataSet intervals        
        #print(" Interval : " + str(x) )
        InputStructure.append( [] )

        for z in range(regressionMod+1) :                ## Secondary Iterator, used to retrospect on n past dataSet intervals, and add them to current slot            
            #print("  Regression : " + str(z))
            
            for y in range( usedDataSets ):              ## Third Iterator, used data sets                
                #print("   DataSet : " + str(y))
    
                for k in range( len( dataSet[y][x-z] ) ):  ## Fourth Iterator, iterate for each individual value in each time interval set
                    #print("    Element : " + str(k))
                    InputStructure[-1].append(dataSet[y][x][k])    

    inputLayerSize = len(InputStructure[0])

    ##----------------------------------------------- Set Output -------------------------------------------##
    
    tempData = dsh.GetDataArray_SQL_AllCols('proc_Ord0_Data_'+modelTimeInerval+'_s')

    OutputStructure = []

    outputIndexArray_len = len(outputIndex_Array)

    for x in range( 1+regressionMod ,dataLength):

        OutputStructure.append( [0,] * outputIndexArray_len )

        for y in range(outputIndexArray_len ):
            
            match(outputIndex_Array[y]):

                case 'DHL':                 

                    OutputStructure[-1][y] = tempData[x][0]

                case 'DOC':

                    OutputStructure[-1][y] = tempData[x][1]

                case 'DHO':

                    OutputStructure[-1][y] = tempData[x][2]

                case 'DLC':

                    OutputStructure[-1][y] = tempData[x][3]

                case 'DV':

                    OutputStructure[-1][y] = tempData[x][4]

                case 'DTMR':

                    if modelTimeInerval == '1d':

                        OutputStructure[-1][y] = tempData[x][10]     

                    if modelTimeInerval == '1h':

                        OutputStructure[-1][y] = tempData[x][6]   
                        
                    if modelTimeInerval == '15m':

                        OutputStructure[-1][y] = tempData[x][5]

                case 'DP':

                    if modelTimeInerval == '1d':

                        OutputStructure[-1][y] = tempData[x][14]     

                    if modelTimeInerval == '1h':

                        OutputStructure[-1][y] = tempData[x][7]   
                        
                    if modelTimeInerval == '15m':

                        OutputStructure[-1][y] = tempData[x][6]

                case 'DTC':

                    if modelTimeInerval == '1d':

                        OutputStructure[-1][y] = tempData[x][15]     

                    if modelTimeInerval == '1h':

                        OutputStructure[-1][y] = tempData[x][8]   
                        
                    if modelTimeInerval == '15m':

                        OutputStructure[-1][y] = tempData[x][7]

    print()
    print(  'InputStructure len   : ' + str(len(InputStructure)) )
    print(  'InputStructure len[0]: ' + str(len(InputStructure[0]))   )
    print()
    print(  'OutputStructure len   : ' + str(len(OutputStructure)) )
    print(  'OutputStructure len[0]: ' + str(len(OutputStructure[0])) )

    ## last input value is ignored (no future correspondance)

    ## first (regressionMod) input value is ignored ( no regression size match )

    ## first (1+regressionMod) output value is ignored (no past correspondance and no regression size match )

    ##--------------------------------------- Save Model Input Output Data ---------------------------------##
    
    np.save(modelFolderPath + str("/Output_Data"), np.array(OutputStructure) )
    np.save(modelFolderPath + str("/Input_Data") , np.array(InputStructure)  )
    
    ##--------------------------------------- Create Model -------------------------------------------------##


    inputLayer_settings = layers.Dense( neuronStructure_Array[0] , activation = actFunc , input_shape = (inputLayerSize,))
    outputLayer_settings = layers.Dense( outputIndexArray_len ,activation = actFunc)

    layers_ = []

    layers_.append( inputLayer_settings )
    
    for x in range(1,len(neuronStructure_Array)):
        layers_.append( layers.Dense( int(x),activation = actFunc)  )

    layers_.append(outputLayer_settings)

    model = keras.Sequential(layers_)
    
    opt = 0
    
    match(str(optimizer_)):
        case "adam":
            opt = optimizers.Adam(learning_rate= float(learningRate))

    if opt == 0:
        print(" optimizer not defined correctly ")
        return

    model.compile(optimizer = opt, loss = loss_)
 
    model.save( str(modelFolderPath + "/modelData.keras"), '.keras' )

#def TrainModel("test",r,cycles,batchSize):
#    np.load()    

if __name__ == "__main__":
    CreateNewModel("test",[10,10,10,10],'relu','1d',['P0','S'],1,['DP','DTC','DV'],'adam','mse','0.001') 
