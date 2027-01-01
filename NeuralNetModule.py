import ast
import io
import json
import zipfile
import h5py
import numpy as np
import dataSourceHandler as dsh
import dataProcessingModule as dpm
import clusterAnalysisModule as cam
import TopologyModule as tpm
import os 
import sys
from datetime import datetime,timezone

# name                  : model name in stored file
# neuronStructure_Array : Nx1 array, for n in N, n = neuron count per compute layer
# actFunc               : neuron activation Function 
# errorType             : quadratic,linear etc.
# modelTimeInterval     : '1d' '1h' '15m' , where the data is sourced from in the dsm module
# dataType_Array        : [R,P0,P1,S,O,N,C,B,W1,W2,V,Q,T] || this will determine the size of the input layer, array with IDs for data sourcing from the dsm module , C = current cluster in each indicator space ( clusterAnalysisModule ) , V = recent mean range , Q = the same from the 15m candles inside each hour ( only 1h ) , T = hour and weekday of the predicted candle
# regressionMod         : [0,inf]                 || this will also determine the size of the input layer, how many extra past candles are fed to the input layer, { value = 0 => [n-1] input -> [n] output } { value = 1 => [n-1][n-2] input -> [n] output }
# outputIndex_Array     : the output type is an array of IDs that map to the SQL table of proc_Ord0_Data_ , from which n values are selected as outputs 
# optimization_         : optimization functions
#loss_                  : loss functions 	
#MSE	squared error (default regression)
#MAE	absolute error (robust to outliers)
#Huber	mix of MSE + MAE (often best for finance)


# keras loads tensorflow , which takes seconds : only the functions that create or train a network import it
# the window opens and predicts without waiting for it

fileAdress = os.getcwd() + '/NN/'


# creates model folder 
# model folder contians 
# > Meta Data : model settings ( neuronStructure_Array,actFunc,modelTimeInerval,dataType_Array,regressionMod,outputIndex_Array,optimizer_,loss_,learningRate) , .txt
# > InputSet  : np array in binary format
# > OutputSet : np array in binary format
# > CurrentSet : outputs of the current candle of each sample , np array in binary format
# > Model Weights and structure : .keras               
# > Normalization : mean and std of the training part, .npz , created by TrainModel
# > Clusters : clusters of the training part, .npz , only with the C data type

inputTables = {
    'R'  : 'rawData_{}_s',
    'P0' : 'proc_Ord0_Data_{}_s',
    'P1' : 'proc_Ord1_Data_{}_s',
    'S'  : 'secondOrderDelta_{}_s',
    'O'  : 'operatorAnalysis_{}_s',
}

rowTables = { **inputTables , 'V' : 'proc_Ord0_Data_{}_s' , 'N' : 'nestedVertexComputation_1h_15min_s' }     ## processed table with one row per candle that each data type uses

rawColumns = 'open,high,low,close,volume,tradeCount,takerVolume'   ## by name, the table may also hold the candle time

outputColumns = ['DHL','DOC','DHO','DLC','DV','DTMR','DP','DTC']

trainShare      = 0.70
validationShare = 0.15   ## the remaining 15% is the test part


topologyColumns = {
    'B'  : 'aproxBottleneckDistance',
    'W1' : 'wassersteinDistance_1',
    'W2' : 'wassersteinDistance_2',
}


# distances of the newest day and week already closed when each candle closes, which is when the next one is predicted
# columns : day H0 , day H1 , week H0 , week H1 , NaN if that period has no distance

def LoadTopologyTable(modelTimeInterval,dataType,last=None):

    column = topologyColumns[dataType]

    closeTimes = [ x[0] + dsh.INTERVAL_MS[modelTimeInterval] for x in dsh.GetDataArray_SQL('rawData_'+modelTimeInterval+'_s','openTime',last) ]

    table = []

    for period,(_,_,periodMs) in tpm.PERIODS.items():

        rows = dsh.GetDataArray_SQL('persistenceDistance_'+period , f'periodEnd,{column}_H0,{column}_H1')

        distances = { periodEnd : (H0,H1) for periodEnd,H0,H1 in rows }

        table.append( [ distances.get( tpm.periodStart(x,periodMs) , (np.nan,np.nan) ) for x in closeTimes ] )

    return np.hstack(table)


rangeWindows = [1,3,6,24,168]     ## candles averaged by the V data type , on 1h the last two are a day and a week


# mean range ( DHL ) of the last candles, the current one included , one column per window , NaN until there are enough candles

def LoadRangeTable(modelTimeInterval,last=None):

    DHL = [ np.nan if x[0] is None else x[0] for x in dsh.GetDataArray_SQL('proc_Ord0_Data_'+modelTimeInterval+'_s','DHL',last) ]

    return np.array( [ dpm.MovingAverage(DHL,window) for window in rangeWindows ] ).T


# the same means for the average range of the 15m candles inside each hour , paired by time
# four candles , or the ones left by an exchange stop , NaN without any or if the 15m candles end before the hour does

def LoadQuarterRangeTable(last=None):

    hours = [ x[0] for x in dsh.GetDataArray_SQL('rawData_1h_s','openTime',last) ]

    DHL = { openTime : float(high) / float(low) * 100 for openTime,high,low in dsh.GetDataArray_SQL(
            f'rawData_15m_s WHERE openTime >= {min( hours , default = 0 )}' , 'openTime,high,low' ) }

    end = max( DHL , default = 0 ) + dsh.INTERVAL_MS['15m']

    hourRange = []

    for openTime in hours:

        nextHour = openTime + dsh.INTERVAL_MS['1h']

        inside = [ DHL[x] for x in range( openTime , nextHour , dsh.INTERVAL_MS['15m'] ) if x in DHL ]

        hourRange.append( sum(inside) / len(inside) if inside and nextHour <= end else np.nan )

    return np.array( [ dpm.MovingAverage(hourRange,window) for window in rangeWindows ] ).T


# hour ( 24 columns ) and weekday ( 7 columns , monday first ) of the candle that is predicted , UTC , 1 in its columns and 0 in the others

def LoadTimeTable(modelTimeInterval,last=None):

    nextOpen = np.array( [ x[0] + dsh.INTERVAL_MS[modelTimeInterval] for x in dsh.GetDataArray_SQL('rawData_'+modelTimeInterval+'_s','openTime',last) ] , dtype = np.int64 )   ## also without candles

    hours = nextOpen // dsh.INTERVAL_MS['1h']

    return np.hstack( [ np.eye(24)[ hours % 24 ] , np.eye(7)[ ( hours // 24 + 3 ) % 7 ] ] )   ## 1970-01-01 was a thursday


# one row per candle, oldest first, with the columns of every selected table side by side
# clusterSpaces : fitted clusters, only needed for the C data type
# last : number of rows , the last ones , None for all , as the C data type needs. The means of the first ones are NaN

def LoadInputTable(modelTimeInterval,dataType_Array,clusterSpaces=None,last=None):

    dataSet = []

    for x in dataType_Array:

        if x == 'C':
            dataSet.append( np.array( cam.ClusterInput(modelTimeInterval,clusterSpaces) , dtype = float ) )
            continue

        if x in topologyColumns:
            dataSet.append( LoadTopologyTable(modelTimeInterval,x,last) )
            continue

        if x == 'V':
            dataSet.append( LoadRangeTable(modelTimeInterval,last) )
            continue

        if x == 'Q' and modelTimeInterval == '1h':
            dataSet.append( LoadQuarterRangeTable(last) )
            continue

        if x == 'T':
            dataSet.append( LoadTimeTable(modelTimeInterval,last) )
            continue

        if x == 'N' and modelTimeInterval == '1h':
            tableName = 'nestedVertexComputation_1h_15min_s'
        elif x in inputTables:
            tableName = inputTables[x].format(modelTimeInterval)
        else:
            raise ValueError("data type not available for " + str(modelTimeInterval) + " : " + str(x))

        dataSet.append( np.array( dsh.GetDataArray_SQL( tableName , rawColumns if x == 'R' else '*' , last ) , dtype = float ) )   ## NULL becomes NaN

    tables = [ 'rawData_{}_s' ] + [ rowTables[x] for x in dataType_Array if x in rowTables ]

    counts = set( len(x) for x in dataSet ) if last is None else set( dsh.CountRows_SQL( x.format(modelTimeInterval) ) for x in tables )     ## the last rows of a table without the newest candles are of other candles

    if len(counts) != 1:
        raise ValueError('processed data does not match the candles, run "Clear and Process Raw Data"')

    return np.hstack(dataSet)


# inputs of the simple formula that the range models are compared with ( recent mean ranges , hour and weekday )

formulaDataTypes = ['V','T']


# current candle first, followed by the regressionMod previous ones

def BuildInputRow(table,x,regressionMod):

    return np.concatenate( [ table[x-z] for z in range(regressionMod+1) ] )


# a sample at candle x has
# input  : candles [x-regressionMod , x]
# output : selected values of candle x+1
# returns the x of every sample without NaN or infinite values, oldest first

def ValidSampleIndex(table,targets,regressionMod):

    validInput  = np.isfinite(table).all(axis=1)
    validOutput = np.isfinite(targets).all(axis=1)

    return np.array( [ x for x in range( regressionMod , len(table)-1 )
                       if validInput[x-regressionMod:x+1].all() and validOutput[x+1] ] , dtype = int )


# clusters fitted on the candles of the training part only
# the cluster input is never invalid, so the samples are the same with and without it

def FitTrainingClusters(modelTimeInterval,dataType_Array,regressionMod,targets):

    otherTypes = [ x for x in dataType_Array if x != 'C' ]

    table = LoadInputTable(modelTimeInterval,otherTypes) if otherTypes else np.empty( (len(targets),0) )

    sampleIndex = ValidSampleIndex(table,targets,regressionMod)

    train,_,_ = SplitByTime(len(sampleIndex))

    if len(sampleIndex[train]) == 0:
        raise ValueError("no valid samples, import more days")

    return cam.FitClusterSpaces( modelTimeInterval , sampleIndex[train][-1]+1 )


# returns inputs, outputs, the outputs of the current candle of each sample,
# the clusters used by the C data type ( None without it ) and the current candle of each sample

def BuildSamples(modelTimeInterval,dataType_Array,regressionMod,outputIndex_Array):

    for x in outputIndex_Array:
        if x not in outputColumns:
            raise ValueError("output not available : " + str(x))

    targets = np.array( dsh.GetDataArray_SQL('proc_Ord0_Data_'+modelTimeInterval+'_s' , ','.join(outputIndex_Array)) , dtype = float )

    if len(targets) != len( dsh.GetDataArray_SQL('rawData_'+modelTimeInterval+'_s','openTime') ):
        raise ValueError('processed data does not match the candles, run "Clear and Process Raw Data"')

    if len(targets) == 0:
        raise ValueError("no valid samples, import more days")

    clusterSpaces = FitTrainingClusters(modelTimeInterval,dataType_Array,regressionMod,targets) if 'C' in dataType_Array else None

    table = LoadInputTable(modelTimeInterval,dataType_Array,clusterSpaces)

    if len(table) != len(targets):
        raise ValueError('processed data does not match the candles, run "Clear and Process Raw Data"')

    sampleIndex = ValidSampleIndex(table,targets,regressionMod)

    if len(sampleIndex) == 0:
        raise ValueError("no valid samples, import more days")

    return np.array( [ BuildInputRow(table,x,regressionMod) for x in sampleIndex ] ),targets[sampleIndex+1],targets[sampleIndex],clusterSpaces,sampleIndex


# the window works without keras , start.bat does not install it

def ImportKeras():

    try:
        import keras

    except ModuleNotFoundError as error:     ## keras , or tensorflow when only that one is missing
        raise ValueError(f"{error.name} is not installed, install the packages of requirements.txt first, the README says how") from error

    except ImportError as error:     ## tensorflow needs files that no package brings
        raise ValueError(f"tensorflow does not start, on Windows install the Microsoft Visual C++ Redistributable (x64) : {error}") from error

    return keras


# save writes the whole file at the path it receives
# the file only gets its name when it is complete , closing the program in the middle never leaves half of it there

def SaveWhole(path,save):

    start,extension = os.path.splitext(path)
    partPath = start + "_part" + extension

    save(partPath)
    os.replace(partPath,path)


# the network is the last file to be written , a folder without it was interrupted and is filled again

def CreateNewModel(name,neuronStructure_Array,actFunc,modelTimeInerval,dataType_Array,regressionMod,outputIndex_Array,optimizer_,loss_,learningRate):

    keras = ImportKeras()

    ##----------------------------------------------- Set Domain ------------------------------------------##
    
    print(" --- Create New Model --- ")

    if any( os.path.exists( fileAdress + str(name) + file ) for file in ["/modelData.keras","/normalization.npz"] ):
        print(" Neural Net Name already exists")
        return 

    if str(optimizer_) != 'adam':
        raise ValueError("optimizer not available : " + str(optimizer_))

    InputStructure,OutputStructure,CurrentStructure,clusterSpaces,sampleIndex = BuildSamples(modelTimeInerval,dataType_Array,regressionMod,outputIndex_Array)

    FormulaStructure = LoadInputTable(modelTimeInerval,formulaDataTypes)[sampleIndex] if 'DHL' in outputIndex_Array else None

    ##--------------------------------------- Create Model -------------------------------------------------##

    layers_ = [ keras.Input( shape = (InputStructure.shape[1],) ) ]

    for x in neuronStructure_Array:
        layers_.append( keras.layers.Dense( int(x) , activation = actFunc ) )

    layers_.append( keras.layers.Dense( len(outputIndex_Array) , activation = 'linear' ) )   ## linear, outputs can be negative

    model = keras.Sequential(layers_)

    keras.losses.get(loss_)     ## stops here with a wrong name , compile only looks at it when the training starts
    model.compile(optimizer = keras.optimizers.Adam(learning_rate= float(learningRate)), loss = loss_)
    model.optimizer.build(model.trainable_variables)   ## saved with the model, otherwise Keras warns on load

    ##--------------------------------------- Save Model ---------------------------------------------------##

    ## the folder comes after everything that a wrong setting stops

    modelFolderPath = fileAdress + str(name)

    os.makedirs( modelFolderPath , exist_ok = True )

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

    print()
    print(  'InputStructure len   : ' + str(len(InputStructure)) )
    print(  'InputStructure len[0]: ' + str(len(InputStructure[0]))   )
    print()
    print(  'OutputStructure len   : ' + str(len(OutputStructure)) )
    print(  'OutputStructure len[0]: ' + str(len(OutputStructure[0])) )

    ##--------------------------------------- Save Model Input Output Data ---------------------------------##
    
    np.save(modelFolderPath + str("/Output_Data"), OutputStructure )
    np.save(modelFolderPath + str("/Input_Data") , InputStructure  )
    np.save(modelFolderPath + str("/Current_Data") , CurrentStructure )

    if FormulaStructure is not None:
        np.save(modelFolderPath + str("/Formula_Data") , FormulaStructure )

    if clusterSpaces is not None:
        cam.SaveClusterSpaces( modelFolderPath + "/clusters.npz" , clusterSpaces )
    
    SaveWhole( modelFolderPath + "/modelData.keras" , model.save )


def ReadMetaData(name):

    metaData = {}

    path = fileAdress + str(name) + "/metaData.txt"

    if not os.path.exists(path):

        if any( os.path.exists( fileAdress + str(name) + "/" + x ) for x in ["modelData.keras","normalization.npz"] ):     ## CreateNewModel does not write over these
            raise ValueError("metaData.txt is missing : " + str(name) + ", delete the folder of the model and run python NeuralNetModule.py")

        raise ValueError("model is missing : " + str(name) + ", run python NeuralNetModule.py")

    try:
        with open(path) as f:
            for line in f:
                key,value = line.split(':',1)
                metaData[key.strip()] = value.strip()

        for key in ['neuronStructure_Array','dataType_Array','regressionMod','outputIndex_Array']:
            metaData[key] = ast.literal_eval(metaData[key])

    except (KeyError,ValueError,SyntaxError):
        raise ValueError("metaData.txt is damaged : " + str(name) + ", delete the folder of the model and run python NeuralNetModule.py")

    return metaData


# slices for train, validation and test, in time order

def SplitByTime(sampleCount):

    trainEnd      = round( sampleCount * trainShare )
    validationEnd = round( sampleCount * (trainShare + validationShare) )

    return slice(0,trainEnd),slice(trainEnd,validationEnd),slice(validationEnd,sampleCount)


def LoadSampleArray(name,file):

    try:
        return np.load( fileAdress + str(name) + "/" + file )

    except PermissionError:     ## the file can be fine , here and without memory
        raise ValueError(file + " is in use by another program : " + str(name) + ", try again")

    except MemoryError:
        raise

    except Exception:     ## each kind of damage has its own
        raise ValueError(file + " is missing or damaged : " + str(name) + ", delete the folder of the model and run python NeuralNetModule.py")


def LoadSamples(name):

    return LoadSampleArray(name,"Input_Data.npy"),LoadSampleArray(name,"Output_Data.npy")


def LoadNormalization(name):

    path = fileAdress + str(name) + "/normalization.npz"

    if not os.path.exists(path):

        if not os.path.exists( fileAdress + str(name) + "/Input_Data.npy" ):     ## the models of the project come without it , this one can not be trained
            raise ValueError("normalization.npz is missing : " + str(name) + ", delete the folder of the model and run python NeuralNetModule.py")

        raise ValueError("model is not trained : " + str(name) + ", run python NeuralNetModule.py")

    try:
        with np.load(path) as f:
            return { key : f[key] for key in ['inputMean','inputStd','outputMean','outputStd'] }

    except PermissionError:     ## the file can be fine , here and without memory
        raise ValueError("normalization.npz is in use by another program : " + str(name) + ", try again")

    except MemoryError:
        raise

    except Exception:     ## each kind of damage has its own
        raise ValueError("normalization.npz is damaged : " + str(name) + ", delete the folder of the model and run python NeuralNetModule.py")


# maxCycles : upper limit of epochs
# patience  : epochs without validation improvement before stopping, the best weights are kept
# returns the loss history

def TrainModel(name,maxCycles,batchSize,patience):

    keras = ImportKeras()

    modelPath = fileAdress + str(name) + "/modelData.keras"

    X,Y = LoadSamples(name)

    train,validation,_ = SplitByTime(len(X))

    norm = { 'inputMean'  : X[train].mean(axis=0) , 'inputStd'  : X[train].std(axis=0) ,
             'outputMean' : Y[train].mean(axis=0) , 'outputStd' : Y[train].std(axis=0) }

    for key in ['inputStd','outputStd']:
        norm[key][ norm[key] == 0 ] = 1     ## constant columns

    X = ( X - norm['inputMean']  ) / norm['inputStd']
    Y = ( Y - norm['outputMean'] ) / norm['outputStd']

    model = keras.models.load_model(modelPath)

    earlyStop = keras.callbacks.EarlyStopping( monitor = 'val_loss' , patience = patience , restore_best_weights = True )

    history = model.fit( X[train] , Y[train] , validation_data = (X[validation],Y[validation]) ,
                         epochs = maxCycles , batch_size = batchSize , callbacks = [earlyStop] , verbose = 0 )

    SaveWhole( modelPath , model.save )
    SaveWhole( fileAdress + str(name) + "/normalization.npz" , lambda path : np.savez(path,**norm) )

    return history.history


minimumDays = 50     ## of candles , to train a network


# creates and trains the model if it has no training , because it is new or because it was interrupted before the end
# a trained model is never trained again , so it does not start with too few candles

def TrainMissingModel(name,interval,dataType_Array,regressionMod,output):

    if os.path.exists( fileAdress + str(name) + "/normalization.npz" ):     ## the last file that TrainModel writes
        return

    if len( dsh.GetDataArray_SQL('rawData_'+interval+'_s','openTime') ) * dsh.INTERVAL_MS[interval] < minimumDays * dsh.INTERVAL_MS['1d']:
        raise ValueError(f"not enough candles to train, import at least {minimumDays} days")

    keras = ImportKeras()

    keras.utils.set_random_seed(0)

    if os.path.exists( fileAdress + str(name) + "/modelData.keras" ) and not os.path.exists( fileAdress + str(name) + "/Input_Data.npy" ):
        LoadNormalization(name)     ## stops with the reason

    CreateNewModel(name,[10,10,10,10],'relu',interval,dataType_Array,regressionMod,[output],'adam','mae','0.001')     ## does nothing if the network of the interrupted one is there
    TrainModel(name,200,256,8)


activations = { 'linear' : lambda x : x , 'relu' : lambda x : np.maximum(x,0) }


# kernel , bias and activation of each layer that keras saved
# None if there is anything else than what CreateNewModel makes with these activations

def ReadLayers(modelPath):

    try:
        with zipfile.ZipFile(modelPath) as model , h5py.File( io.BytesIO( model.read("model.weights.h5") ) , "r" ) as weights:

            network = json.loads( model.read("config.json") )
            layers = [ x for x in network["config"]["layers"] if x["class_name"] != "InputLayer" ]
            output = []

            for x,layer in enumerate(layers):

                saved = weights[ f"layers/dense_{x}/vars" if x > 0 else "layers/dense/vars" ]     ## numbered by their order , the names in the config can differ
                kernel,bias = [ saved[key][()] for key in sorted(saved) ]

                output.append( [ kernel , bias , activations[ str(layer["config"]["activation"]) ] ] )

    except (KeyError,ValueError,OSError,zipfile.BadZipFile):
        return None

    return output if network["class_name"] == "Sequential" and all( x["class_name"] == "Dense" for x in layers ) else None


# keras does not look at the checksums of the file , it would predict with the damaged weights

def IsWhole(modelPath):

    try:
        with zipfile.ZipFile(modelPath) as model:
            return model.testzip() is None and { "config.json" , "model.weights.h5" } <= set( model.namelist() )

    except PermissionError:     ## the file can be fine , here and without memory
        raise ValueError(os.path.basename(modelPath) + " is in use by another program : " + os.path.basename( os.path.dirname(modelPath) ) + ", try again")

    except MemoryError:
        raise

    except Exception:     ## each kind of damage has its own
        return False


# the same as model.predict , without keras if it can

def RunNetwork(name,X):

    modelPath = fileAdress + str(name) + "/modelData.keras"

    if not IsWhole(modelPath):
        raise ValueError("modelData.keras is missing or damaged : " + str(name) + ", delete the folder of the model and run python NeuralNetModule.py")

    layers = ReadLayers(modelPath)

    if layers is None:
        keras = ImportKeras()
        return keras.models.load_model( modelPath , compile = False ).predict( X , verbose = 0 )

    for kernel,bias,actFunc in layers:
        X = actFunc( X @ kernel + bias )

    return X


# X in original units , returns predictions in original units

def PredictSamples(name,X):

    norm = LoadNormalization(name)

    return RunNetwork( name , ( X - norm['inputMean'] ) / norm['inputStd'] ) * norm['outputStd'] + norm['outputMean']


# open time of the candle after the last one in the data base , ms UTC

def NextOpenTime(modelTimeInterval):

    return dsh.GetDataArray_SQL('rawData_'+modelTimeInterval+'_s','MAX(openTime)')[0][0] + dsh.INTERVAL_MS[modelTimeInterval]


def FormatTime(openTime):

    return datetime.fromtimestamp(openTime/1000,timezone.utc).strftime('%Y-%m-%d %H:%M UTC')


# predicts the candle after the last one in the data base , returns { output name : value }

def PredictNextCandle(name):

    metaData = ReadMetaData(name)

    clusterSpaces = cam.LoadClusterSpaces( fileAdress + str(name) + "/clusters.npz" ) if 'C' in metaData['dataType_Array'] else None

    candleCount = dsh.CountRows_SQL( 'rawData_'+metaData['modelTimeInerval']+'_s' )

    if candleCount <= metaData['regressionMod']:
        raise ValueError("not enough candles, import more days")

    last = candleCount if 'C' in metaData['dataType_Array'] else max(rangeWindows) + metaData['regressionMod']     ## for the longest mean , with years of candles the whole table takes a second

    table = LoadInputTable( metaData['modelTimeInerval'] , metaData['dataType_Array'] , clusterSpaces , last = last )

    inputRow = BuildInputRow( table , len(table)-1 , metaData['regressionMod'] )

    if not np.isfinite(inputRow).all():

        table = LoadInputTable( metaData['modelTimeInerval'] , metaData['dataType_Array'] , clusterSpaces )

        if 'Q' in metaData['dataType_Array'] and np.isfinite( LoadRangeTable(metaData['modelTimeInerval'])[-1] ).all():     ## the 1h candles are enough
            raise ValueError(f"some of the last {max(rangeWindows)} hours have no 15m candles, import them too")

        if np.isnan(table).all(axis=0).any():     ## an input without a value in any candle , as a mean of 168 candles when there are fewer
            raise ValueError("not enough candles, import more days")

        raise ValueError("latest candles have invalid values")

    prediction = PredictSamples( name , inputRow.reshape(1,-1) )[0]

    if not np.isfinite(prediction).all():     ## the training diverged
        raise ValueError("network gives invalid values : " + str(name) + ", delete the folder of the model and run python NeuralNetModule.py")

    return { key : max( 100.0 , float(value) ) if key == 'DHL' else float(value) for key,value in zip(metaData['outputIndex_Array'],prediction) }   ## the high is never below the low


# mae       : mean absolute error, in percentage points
# direction : % of candles with the right up / down call against the reference , None if the method never makes a call

def ScorePrediction(predicted,actual,reference):

    moved = actual != reference

    direction = None

    if (predicted != reference).any():
        direction = float( np.mean( np.sign(predicted-reference)[moved] == np.sign(actual-reference)[moved] ) * 100 )

    return { 'mae' : float( np.mean( np.abs(predicted-actual) ) ) , 'direction' : direction }


# linear regression with the least absolute error, by reweighted least squares
# returns the function that predicts

def FitLeastAbsolute(X,Y):

    mean,std = X.mean(axis=0),X.std(axis=0)
    std[std == 0] = 1

    addIntercept = lambda x : np.column_stack( [ np.ones(len(x)) , ( x - mean ) / std ] )

    A = addIntercept(X)
    weights = np.ones(len(Y))

    for _ in range(40):
        G = A * weights[:,None]
        beta = np.linalg.solve( G.T @ A + 1e-6 * np.eye(A.shape[1]) , G.T @ Y )
        weights = 1 / np.maximum( np.abs( Y - A @ beta ) , 1e-3 )

    return lambda x : addIntercept(x) @ beta


# score of the simple formula on the test part , None if the model was created without its inputs or there are too few candles

def EvaluateFormula(name,Y,reference):

    if not os.path.exists( fileAdress + str(name) + "/Formula_Data.npy" ):
        return None

    X = LoadSampleArray(name,"Formula_Data.npy")

    train,_,test = SplitByTime(len(X))

    fitRows = np.isfinite(X[train]).all(axis=1)

    if fitRows.sum() <= X.shape[1] or not np.isfinite(X[test]).all():
        return None

    predict = FitLeastAbsolute( X[train][fitRows] , Y[train][fitRows] )

    return ScorePrediction( predict(X[test]) , Y[test] , reference[test] )


# weights of the range of the next 24 hours ( all in % ) : of the mean ranges of the last hours , as in rangeWindows ,
# of the hour in which the 24 hours start and of the weekdays that they touch , monday first , UTC
# least absolute error on the candles of 2018 to 2025
# with weights of earlier years only , from 2021 to 2026 they are as good as fitting them on the last 300 days ( error 1% lower , on three other coins from 2.3% lower to 0.7% higher ) and the error is 8% lower than fitting them on 50 ( 3076 moments )

nextDayWeights = {
    'means'    : [ 0.216 , 0.138 , 0.558 , 0.830 , 2.146 ] ,
    'hours'    : [ 0.70 , 0.65 , 0.68 , 0.70 , 0.72 , 0.74 , 0.76 , 0.77 , 0.75 , 0.72 , 0.70 , 0.70 ,
                   0.68 , 0.66 , 0.60 , 0.52 , 0.51 , 0.49 , 0.52 , 0.55 , 0.57 , 0.61 , 0.62 , 0.67 ] ,
    'weekdays' : [ 1.01 , -0.08 , 0.32 , 0.24 , 0.29 , -1.45 , -0.33 ] ,
}


# range ( DHL ) of the 24 hours after each row of the inputs of the simple formula

def NextDayRange(table):

    means,hours,week = np.split( table , [ len(rangeWindows) , len(rangeWindows) + 24 ] , axis = 1 )

    nextWeekday = ( hours @ np.arange(24) / 24 )[:,None]     ## part of the 24 hours in the weekday after the one of the first hour
    week = ( 1 - nextWeekday ) * week + nextWeekday * np.roll(week,1,axis=1)

    predicted = ( means - 100 ) @ nextDayWeights['means'] + hours @ nextDayWeights['hours'] + week @ nextDayWeights['weekdays']

    return 100 + np.maximum( 0 , predicted )   ## the high is never below the low


# range ( DHL ) of the 24 hours after the last 1h candle in the data base , None if there are too few candles for the longest mean
# the first of them is usually already running : what it moved counts as one more closed hour if that gives a larger range
# without it , after a move of more than 0.4 times the range predicted before that hour , their range had 4% to 9% more error in each year since 2019

def PredictNextDay():

    table = LoadInputTable('1h',formulaDataTypes,last = max(rangeWindows))

    if len(table) < max(rangeWindows):
        return None

    if not np.isfinite(table[-1]).all():
        raise ValueError("latest candles have invalid values")

    rows = table[-1:]

    hour = RunningCandle('1h')

    if hour is not None:
        ranges = np.append( table[-max(rangeWindows):,0] , hour[0] / hour[1] * 100 )     ## the first mean is the one of a single hour
        means = [ ranges[-window:].mean() for window in rangeWindows ]
        rows = np.vstack( [ rows , np.append( means , rows[0,len(means):] ) ] )

    return float( NextDayRange(rows).max() )


# ranges ( DHL ) predicted for the stored candles , each one with the candles before it only , and the ones that came
# name : model with DHL as its output , None : the next 24 hours after each 1h candle
# rows of [ open time , predicted , real , how far the price went from the last close , up or down ] , oldest first , without what a stop of the exchange cut

def PastRanges(name):

    interval,dataTypes,history,ahead = '1h',formulaDataTypes,0,24

    if name is not None:
        metaData = ReadMetaData(name)
        interval,dataTypes,history,ahead = metaData['modelTimeInerval'],metaData['dataType_Array'],metaData['regressionMod'],1

    table = LoadInputTable(interval,dataTypes)

    openTimes,high,low,close = np.array( dsh.GetDataArray_SQL('rawData_'+interval+'_s','openTime,high,low,close') , dtype = float ).reshape(-1,4).T

    last = np.arange( history , len(table) - ahead )     ## the last candle that each prediction knows

    X = np.hstack( [ table[last-z] for z in range(history+1) ] )     ## as in BuildInputRow

    use = np.isfinite(X).all(axis=1) & ( openTimes[last+ahead] - openTimes[last] == ahead * dsh.INTERVAL_MS[interval] )
    X,last = X[use],last[use]

    if len(last) == 0:
        return np.empty( (0,4) )

    predicted = NextDayRange(X) if name is None else np.maximum( 100.0 , PredictSamples(name,X)[:,0] )

    after = last[:,None] + np.arange( 1 , ahead+1 )

    highest,lowest = high[after].max(axis=1) , low[after].min(axis=1)

    moved = np.maximum( highest / close[last] , close[last] / lowest )

    return np.column_stack( [ openTimes[last+1] , predicted , highest / lowest * 100 , moved * 100 ] )


# the next candle is usually already running , what it moved until now says part of its range
# weights when 0 , 1/4 , 1/2 , 3/4 and all of its time is over : of the range predicted before it started , of the range that already happened
# and of the distance from the price to the nearest end of that range ( all in % )
# first the weights for the range of the whole candle , then for the limit that 8 in 10 candles do not pass
# least absolute error on 54004 hours until 2025 , and the same ones are right for 15m. Between them by the square root of the time , a range grows like it
# at each minute , 2020 to 2026 : 77% to 95% below the limit in each year ( the most when little time is left ) , and
# against closed 15m candles only the error is 42% lower in 15m and 17.5% in 1h , over all the minutes

runningWeights = [
    [ ( 1    , 0.90 ,  0    ) , ( 1.41 , 1.20 ,  0    ) ] ,
    [ ( 0.53 , 0.90 , -0.36 ) , ( 0.79 , 1.16 , -0.47 ) ] ,
    [ ( 0.33 , 0.97 , -0.53 ) , ( 0.51 , 1.16 , -0.59 ) ] ,
    [ ( 0.13 , 1.05 , -0.76 ) , ( 0.28 , 1.16 , -0.86 ) ] ,
    [ ( 0    , 1    ,  0    ) , ( 0    , 1    ,  0    ) ] ,
]


# highest , lowest and last price of the next 15m or 1h candle until now , and the part of its time that is over. None if nothing of it is known
# from its closed 15m candles and from the running one of the last download , if it is the one after the stored candles

def RunningCandle(interval):

    start,length = NextOpenTime(interval) , dsh.INTERVAL_MS[interval]

    parts = [ [ float(x) for x in part ] for part in dsh.GetDataArray_SQL(
              f"rawData_15m_s WHERE openTime >= {start} AND openTime < {start + length} ORDER BY openTime" , 'openTime,high,low,close' ) ]     ## not the whole table , with years of candles it stops the window

    end = parts[-1][0] + dsh.INTERVAL_MS['15m'] if len(parts) > 0 else start

    running = dsh.runningCandle

    if running is not None and start <= running[0] < start + length and running[0] == NextOpenTime('15m'):
        parts.append(running[:4])
        end = running[0] + running[4]

    if len(parts) == 0:
        return None

    return max( x[1] for x in parts ) , min( x[2] for x in parts ) , parts[-1][3] , ( end - start ) / length


# DHL : range predicted for that candle before it started
# returns the range that already happened , the prediction with it and that limit ( DHL ) , None if nothing of it is known

def PredictRunningCandle(interval,DHL):

    candle = RunningCandle(interval)

    if candle is None:
        return None

    high,low,close,over = candle

    knots = np.sqrt( np.linspace( 0 , 1 , len(runningWeights) ) )
    weights = [ [ np.interp( np.sqrt(over) , knots , x ) for x in kind ] for kind in np.transpose( runningWeights , (1,2,0) ) ]

    happened = ( high / low - 1 ) * 100
    distance = ( min( high / close , close / low ) - 1 ) * 100

    predicted,limit = [ max( happened , a * ( DHL - 100 ) + b * happened + c * distance ) for a,b,c in weights ]

    return [ 100 + x for x in (happened,predicted,limit) ]


# compares the model on the test part with "no change" and a linear regression on the same inputs
# DP  : close as a percentage of the previous close , no change = 100
# DHL : high as a percentage of the low             , no change = same value as the current candle
#       also compared with a simple formula on the recent mean ranges , hour and weekday

def EvaluateModel(name):

    outputs = ReadMetaData(name)['outputIndex_Array']

    output = 'DP' if 'DP' in outputs else 'DHL'

    if output not in outputs:
        raise ValueError("evaluation needs a DP or DHL output")

    index = outputs.index(output)

    X,Y = LoadSamples(name)
    Y = Y[:,index]

    if output == 'DP':
        reference = np.full(len(Y),100.0)
    else:
        reference = LoadSampleArray(name,"Current_Data.npy")[:,index]

    train,_,test = SplitByTime(len(X))

    norm = LoadNormalization(name)
    X_norm = ( X - norm['inputMean'] ) / norm['inputStd']

    from sklearn.linear_model import LinearRegression     ## here , the window opens earlier without it

    linear = LinearRegression().fit( X_norm[train] , Y[train] )

    result = { 'model'    : ScorePrediction( PredictSamples(name,X[test])[:,index] , Y[test] , reference[test] ) ,
               'noChange' : ScorePrediction( reference[test]                      , Y[test] , reference[test] ) ,
               'linear'   : ScorePrediction( linear.predict(X_norm[test])         , Y[test] , reference[test] ) }

    if output == 'DHL':
        result['formula'] = EvaluateFormula(name,Y,reference)

    return result


# prints the evaluation and the prediction of the next candle
# the sample arrays are not in git , without them the model still predicts but can not be evaluated

def ReportModel(name):

    if os.path.exists( fileAdress + str(name) + "/Input_Data.npy" ):

        print(name, ": mean error ( percentage points ) and right calls of up or down ( % ) on the newest candles , not used in the training")

        for method,score in EvaluateModel(name).items():

            mae,direction = [ '-' if score is None or score[key] is None else f"{score[key]:.{digits}f}" for key,digits in (('mae',3),('direction',1)) ]

            print( f"    {method:<10}{mae:>8}{direction:>8}" )

    else:
        print(name, ": its error is not shown, only a model trained on this computer has the samples for it")     ## no advice to train it again , with few days it gets worse

    prediction = ' , '.join( f"{key} {value:.3f}" for key,value in PredictNextCandle(name).items() )

    print(name, ":", prediction, "for the candle of", FormatTime( NextOpenTime( ReadMetaData(name)['modelTimeInerval'] ) ))


# models : settings of TrainMissingModel by name , a model that fails shows the reason and does not stop the next ones
# returns the names of the ones that failed

def ReportModels(models):

    failed = []

    for name,settings in models.items():

        try:
            TrainMissingModel(name,*settings)
            ReportModel(name)

        except ValueError as error:
            print(name, ":", error)
            failed.append(name)

    return failed


if __name__ == "__main__":

    models = {     ## interval , inputs , past candles and output , the Q model has the least error on 1h , then the V model
        'DP_1h'     : ('1h' ,['P0','S'],1,'DP')  ,
        'DHL_1h'    : ('1h' ,['P0','S'],1,'DHL') ,
        'DHL_1h_V'  : ('1h' ,['V','T'] ,0,'DHL') ,
        'DHL_1h_Q'  : ('1h' ,['V','Q','T'] ,0,'DHL') ,
        'DHL_15m_V' : ('15m',['V','T'] ,0,'DHL') ,
    }

    if ReportModels(models):
        sys.exit(1)
