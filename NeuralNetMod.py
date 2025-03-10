#import tensorflow as tf
#from tensorflow import keras
#import numpy as np
#import openpyxl as ox
#import os

#print("-- init Neural Mod --")

#appDir = os.getcwd()

#inputData = []

#outputData = []

#xlFileAdr = os.getcwd()+"/ExlData.xlsx"
#wb = ox.load_workbook(xlFileAdr) 
#sheet = wb["EuclidModel"]
#sheetSub = wb["BTC15min"]
#sheetMeta = wb["MetaData"]

#dataCount = int(sheetMeta.cell(row = 7, column = 2).value)

#bettiValues = []

##--transpose betti numbers--##
##count = 1
##for x in range(dataCount):
##    if str(sheetSub.cell(row = x+1,column = 5).value) != "None":
##        sheet.cell(row = count, column = 7).value = sheetSub.cell(row = x+1,column = 5).value
##        sheet.cell(row = count, column = 8).value = sheetSub.cell(row = x+1,column = 6).value
##        count += 1
##wb.save(xlFileAdr)
###---------------------------##

#count = 1
#while str(sheet.cell(row = count, column = 1).value) != "None":
     
#    inputData.append((
#                      sheet.cell(row = count, column = 1).value,
#                      sheet.cell(row = count, column = 2).value,
#                      sheet.cell(row = count, column = 3).value,
#                      sheet.cell(row = count, column = 4).value,
#                      sheet.cell(row = count, column = 5).value,
#                      sheet.cell(row = count, column = 6).value,
#                      sheet.cell(row = count, column = 7).value,
#                      sheet.cell(row = count, column = 8).value

#    ))  

#    v = int(sheet.cell(row = count, column = 12).value)

#    if v == 0:
#        outputData.append((1,0,0,0,0,0,0))
#    elif v == 1:
#        outputData.append((0,1,0,0,0,0,0))
#    elif v == 2:
#        outputData.append((0,0,1,0,0,0,0))
#    elif v == 3:
#        outputData.append((0,0,0,1,0,0,0))
#    elif v == 4:
#        outputData.append((0,0,0,0,1,0,0))
#    elif v == 5:
#        outputData.append((0,0,0,0,0,1,0))
#    elif v == 6:
#        outputData.append((0,0,0,0,0,0,1))
#    else:
#        print("=========== ERROR ============")
            
#    count += 1

#maxVal = max(outputData)
#minVal = min(outputData)

##count = 0

##for x in range(outputData.__len__()):

##    #outputData[count] = ( (float(outputData[count])-minVal) / (maxVal-minVal) )

##    print(outputData[count] )
##    count +=1

#inputData = np.array(inputData)
#outputData = np.array(outputData)
#print(inputData.__len__())
#print(outputData.__len__())

#model = keras.Sequential([
#    keras.layers.Dense(32, activation='relu', input_shape=(8,),bias_initializer=tf.keras.initializers.Constant(0.1) ), 
#    keras.layers.Dense(32, activation='relu',bias_initializer=tf.keras.initializers.Constant(0.0)),  
#    keras.layers.Dense(32, activation='relu',bias_initializer=tf.keras.initializers.Constant(-0.1)), 
#    keras.layers.Dense(32, activation='relu',bias_initializer=tf.keras.initializers.Constant(0.0)),   
#    keras.layers.Dense(32, activation='relu',bias_initializer=tf.keras.initializers.Constant(0.1)),   
#    keras.layers.Dense(7, activation='softmax')  
#])

##lr_schedule = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
##    boundaries=[10,20,35],  
##    values=[0.01,0.01, 0.001, 0.0001]  
##)

#optimizer = keras.optimizers.Adam(learning_rate=0.00001) 

#model.compile(optimizer=optimizer, 
#              loss='categorical_crossentropy', 
#              metrics=['accuracy'])

#class_weights = {
#    0: 10.6,  
#    1: 1.8,
#    2: 4.04,  
#    3: 13.15,
#    4: 35.7,
#    5: 200,
#    6: 222
#}

#model.fit(inputData, outputData, epochs=50, batch_size=8, validation_split=0.25, class_weight=class_weights,)


