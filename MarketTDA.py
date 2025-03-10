from tkinter import ANCHOR
import customtkinter as ctk
import NeuralNetMod as NN
import mathModule as mainMod
import os 
import openpyxl as ox 
ctk.set_appearance_mode("dark")  
ctk.set_default_color_theme("blue")  

print("-- init Main Mod --")

root = ctk.CTk()
root.title("CustomTkinter UI")
root.geometry("600x700") 

root.resizable(False, False)

tabview = ctk.CTkTabview(master=root, width = 500, height = 650)
tabview.place(x = 300,y = 5,anchor = ctk.N)

tabview.add("Graphs")  
tabview.add("tab 2")  
tabview.add("Main")  
tabview.add("Topology")  

tabview.set("Main")  

xlFileAdr = os.getcwd()+"/ExlData.xlsx"
wb = ox.load_workbook(xlFileAdr) 

metaDataSheet = wb["MetaData"]

##----------------------------------------------------------Main------------------------------------------------------------##

def UpdateUI():
    print("UpdateUI")

    rawDataCount  = 0
    if str(metaDataSheet.cell(row = 1,column = 2).value) != "None":
        rawDataCount = int(metaDataSheet.cell(row = 1,column = 2).value)
    labelBTCDataCount.configure(text = "BTC-Macro-Data: "+str(rawDataCount))
   
    pDataCount  = 0
    if str(metaDataSheet.cell(row = 1,column = 4).value) != "None":
        pDataCount   = int(metaDataSheet.cell(row = 1,column = 4).value)
    labelBTCPDataCount.configure(text = "BTC-Processed-Data: "+str(pDataCount  ))
   
    sDataCount  = 0
    if str(metaDataSheet.cell(row = 3,column = 2).value) != "None":
        sDataCount   = int(metaDataSheet.cell(row = 3,column = 2).value)
    labelBTCSubDataCount.configure(text = "BTC-Sub-Data: "+str(sDataCount  ))
    
    psDataCount  = 0
    if str(metaDataSheet.cell(row = 3,column = 4).value) != "None":
        psDataCount   = int(metaDataSheet.cell(row = 3,column = 4).value)
       # print("excel data value " + str(metaDataSheet.cell(row = 3,column = 4).value))   
    labelBTCPSubDataCount.configure(text = "BTC-Processed-Sub-Data: "+str(psDataCount  ))
    #print("pre processed data " + str(sDataCount))
    ecDataCount  = 0
    if str(metaDataSheet.cell(row = 2,column = 4).value) != "None":
        sDataCount   = int(metaDataSheet.cell(row = 4,column = 4).value)
    labelBTCEuclidCount.configure(text = "BTC-Euclid-Data: "+str(ecDataCount  ))
   
    tDataCount  = 0
    if str(metaDataSheet.cell(row = 2,column = 4).value) != "None":
        sDataCount   = int(metaDataSheet.cell(row = 4,column = 4).value)
    labelBTCSubBettiCount.configure(text = "BTC-topology-Data: "+str(tDataCount  ))

def DeleteRawData():
    print("FunctionCall")
    UpdateUI()

def ProcessRawData():
    print("FunctionCall")
    if dropdownB.get() == "7_MA":
        mainMod.ProcessBTCData(7)

    elif dropdownB.get() == "25_MA":
        mainMod.ProcessBTCData(25)

    elif dropdownB.get() == "50_MA":
        mainMod.ProcessBTCData(50)

    elif dropdownB.get() == "100_MA":
        mainMod.ProcessBTCData(100)

    elif dropdownB.get() == "200_MA":
        mainMod.ProcessBTCData(200)
    else :
        print("error")


    UpdateUI()

def DownloadRawData():
    print("Download Raw Data")
    if dropdownA.get() == "500":
        mainMod.ImportRawData(1)

    elif dropdownA.get() == "1000":
        mainMod.ImportRawData(2)

    elif dropdownA.get() == "1500":
        mainMod.ImportRawData(3)

    elif dropdownA.get() == "2000":
        mainMod.ImportRawData(4)

    elif dropdownA.get() == "2500":
        mainMod.ImportRawData(5)
    UpdateUI()

def DownloadSubData():
    print("FunctionCall")
    mainMod.GetSubData()
    UpdateUI()

def ProcessSubData():
    print("FunctionCall")
    mainMod.PreProcessSubData()
    UpdateUI()

def ComputeTopology():

    print("FunctionCall")
    mainMod.ComputeBettiNumbers(float(dropdownC.get()))
    UpdateUI()

def ComputeEuclidDistance():
    print("FunctionCall")
    mainMod.ComputeAndSaveEuclidMapping()
    UpdateUI()




labelBTCDataCount = ctk.CTkLabel(tabview.tab("Main"), text = "BTC-Macro-Data: ---")
labelBTCDataCount.place(x = 5,y = 5,anchor = ctk.NW )

labelBTCPDataCount = ctk.CTkLabel(tabview.tab("Main"), text = "BTC-Processed-Data: ---")
labelBTCPDataCount.place(x = 5,y = 40,anchor = ctk.NW )

labelBTCSubDataCount = ctk.CTkLabel(tabview.tab("Main"), text = "BTC-Sub-Data: ---")
labelBTCSubDataCount.place(x = 5,y = 75,anchor = ctk.NW )

labelBTCPSubDataCount = ctk.CTkLabel(tabview.tab("Main"), text = "BTC-Processed-Sub-Data: ---")
labelBTCPSubDataCount.place(x = 5,y = 110,anchor = ctk.NW )

labelBTCSubBettiCount = ctk.CTkLabel(tabview.tab("Main"), text = "BTC-Topology-Data: ---")
labelBTCSubBettiCount.place(x = 5,y = 145,anchor = ctk.NW )

labelBTCEuclidCount = ctk.CTkLabel(tabview.tab("Main"), text = "BTC-Euclid-Data: ---")
labelBTCEuclidCount.place(x = 5,y = 180,anchor = ctk.NW )



button = ctk.CTkButton(tabview.tab("Main"), text="Download Raw Data", command=DownloadRawData, width=150, height=30)
button.place(x = 250,y = 5,anchor = ctk.N )

button = ctk.CTkButton(tabview.tab("Main"), text="Process Raw Data", command=ProcessRawData, width=150, height=30)
button.place(x = 250,y = 40,anchor = ctk.N )

button = ctk.CTkButton(tabview.tab("Main"), text="Download Sub Data", command=DownloadSubData, width=150, height=30)
button.place(x = 250,y = 75,anchor = ctk.N )

button = ctk.CTkButton(tabview.tab("Main"), text="Process Sub Data", command=ProcessSubData, width=150, height=30)
button.place(x = 250,y = 110,anchor = ctk.N )

button = ctk.CTkButton(tabview.tab("Main"), text="Compute Euclid Distance", command=ComputeEuclidDistance, width=150, height=30)
button.place(x = 250,y = 180,anchor = ctk.N )

button = ctk.CTkButton(tabview.tab("Main"), text="Compute Topology", command=ComputeTopology, width=150, height=30)
button.place(x = 250,y = 145,anchor = ctk.N )



dropdownA = ctk.CTkComboBox(tabview.tab("Main"), values=["500", "1000",  "1500", "2000", "2500"])
dropdownA.set("1000")  
dropdownA.place(x =400,y = 5,anchor = ctk.N )

dropdownB = ctk.CTkComboBox(tabview.tab("Main"), values=["7_MA", "25_MA", "50_MA","100_MA","200_MA"])
dropdownB.set("100_MA")  
dropdownB.place(x =400,y = 40,anchor = ctk.N )

dropdownC = ctk.CTkComboBox(tabview.tab("Main"), values=["0.1", "0.15","0.2","0.25", "0.3","0.35","0.4","0.45","0.5","0.55","0.6","0.65","0.7","0.75","0.8"])
dropdownC.set("0.55")  
dropdownC.place(x =400,y = 145,anchor = ctk.N )

labelInfo0 = ctk.CTkLabel(tabview.tab("Main"), text = "requires recompute!")
labelInfo0.place(x = 400,y = 180,anchor = ctk.N )

labelInfo1 = ctk.CTkLabel(tabview.tab("Main"), text = " Info: --- ")
labelInfo1.place(x = 250,y = 210,anchor = ctk.N )


UpdateUI()

##----------------------------------------------------------Graphs-----------------------------------------------------------##

def loadDataFromAPI():

    if dropdown0.get() == "BTC":
        mainMod.GetDataFromAPI(getBTC = True,getETH = False,getSOL = False,saveToExcel = True,cycleCounts = int(dropdown3.get()),timeFrame = dropdown2.get())
    elif dropdown0.get() == "ETH":
        mainMod.GetDataFromAPI(getBTC = False,getETH = True,getSOL = False,saveToExcel = True,cycleCounts = int(dropdown3.get()),timeFrame = dropdown2.get())
    elif dropdown0.get() == "SOL":
        mainMod.GetDataFromAPI(getBTC = False,getETH = False,getSOL = True,saveToExcel = True,cycleCounts = int(dropdown3.get()),timeFrame = dropdown2.get())
    elif dropdown0.get() == "all":
        mainMod.GetDataFromAPI(getBTC = True,getETH = True,getSOL = True,saveToExcel = True,cycleCounts = int(dropdown3.get()),timeFrame = dropdown2.get())

def loadDataFromExcel():
    if dropdown0.get() == "BTC":
        mainMod.GetDataFromExcel(getBTC = True,getETH = False,getSOL = False)
    elif dropdown0.get() == "ETH":
        mainMod.GetDataFromExcel(getBTC = False,getETH = True,getSOL = False)
    elif dropdown0.get() == "SOL":
        mainMod.GetDataFromExcel(getBTC = False,getETH = False,getSOL = True)
    elif dropdown0.get() == "all":
        mainMod.GetDataFromExcel(getBTC = True,getETH = True,getSOL = True)


def Compute():

    mainMod.ComputeData( PlotLinReg = checkbox_var1.get(), PlotDensity = checkbox_var.get(), Min = entryMin.get(),Max = entryMax.get(),DOCp = True,DHLp= True,DMAp= True,MVAp= True,TMR= True,NTMAp= True)

def ComputeSimilarity():

    ma = 7
    if dropdown1.get() == "7_MA":
        ma = 7
    if dropdown1.get() == "25_MA":
        ma = 25
    if dropdown1.get() == "50_MA":
        ma = 50
    if dropdown1.get() == "100_MA":
        ma = 100
    if dropdown1.get() == "200_MA":
        ma = 200


    mainMod.PlotEuclidMap(ma,Min = entryMin.get(),Max = entryMax.get(),axis0Mod = float(slider0.get()),axis1Mod = float(slider1.get()),axis2Mod = float(slider2.get()),axis3Mod = float(slider3.get()),axis4Mod = float(slider4.get()),axis5Mod = float(slider5.get())) 

def ComputeAcumulationChart():

    ma = 7
    if dropdown1.get() == "7_MA":
        ma = 7
    if dropdown1.get() == "25_MA":
        ma = 25
    if dropdown1.get() == "50_MA":
        ma = 50
    if dropdown1.get() == "100_MA":
        ma = 100
    if dropdown1.get() == "200_MA":
        ma = 200

    mainMod.ComputeAcumulation(entry.get(),ma,Min = entryMin.get(),Max = entryMax.get())

dropdown0 = ctk.CTkComboBox(tabview.tab("Graphs"), values=["BTC", "ETH", "SOL","all"])
dropdown0.set("BTC") 
dropdown0.place(x = 170, y = 5,anchor = ctk.N)

dropdown2 = ctk.CTkComboBox(tabview.tab("Graphs"), values=["1h", "4h", "1d","1w","1M"])
dropdown2.set("1d")  
dropdown2.place(x = 330,y = 5,anchor = ctk.N)

dropdown3label = ctk.CTkLabel(tabview.tab("Graphs"), text = "Thousands Of Data Points")
dropdown3label.place(x =170, y = 35,anchor = ctk.N)

dropdown3 = ctk.CTkComboBox(tabview.tab("Graphs"), values=["1", "2", "3"])
dropdown3.set("1")  
dropdown3.place(x =330,y = 35,anchor = ctk.N )

button0 = ctk.CTkButton(tabview.tab("Graphs"), text="LoadDataFromAPI", command=loadDataFromAPI, width=150, height=30)
button0.place(x =170,y = 70,anchor = ctk.N )

button1 = ctk.CTkButton(tabview.tab("Graphs"), text="LoadDataFromExcel", command=loadDataFromExcel, width=150, height=30)
button1.place(x =330,y = 70,anchor = ctk.N )

checkbox_var = ctk.BooleanVar()
checkbox = ctk.CTkCheckBox(tabview.tab("Graphs"), text="Compute Density Maps ?", variable=checkbox_var)
checkbox.place(x =150,y = 105,anchor = ctk.N )

checkbox_var1 = ctk.BooleanVar()
checkbox1 = ctk.CTkCheckBox(tabview.tab("Graphs"), text="Compute Linear Regression?", variable=checkbox_var1)
checkbox1.place(x =350,y = 105,anchor = ctk.N )

dropdown1 = ctk.CTkComboBox(tabview.tab("Graphs"), values=["7_MA", "25_MA", "50_MA","100_MA","200_MA"])
dropdown1.set("100_MA")  
dropdown1.place(x =250,y = 140,anchor = ctk.N )

##switch_var0 = ctk.StringVar(value="off")
##switch0 = ctk.CTkSwitch(
##    master=root,
##    text="PriceMovingAverage_Delta%",
##    variable=switch_var0,
##    onvalue="on",
##    offvalue="off"
##)
##switch0.pack( anchor="w",pady = 5,padx  = 70)

##switch_var1 = ctk.StringVar(value="off")
##switch1 = ctk.CTkSwitch(
##    master=root,
##    text="VolumeMovingAverage_Delta%",
##    variable=switch_var1,
##    onvalue="on",
##    offvalue="off"
##)
##switch1.pack( anchor="w",pady = 5,padx  = 70)

##switch_var2 = ctk.StringVar(value="off")
##switch2 = ctk.CTkSwitch(
##    master=root,
##    text="TakersMakersRatio",
##    variable=switch_var2,
##    onvalue="on",
##    offvalue="off"
##)
##switch2.pack( anchor="w",pady = 5,padx  = 70)

##switch_var3 = ctk.StringVar(value="off")
##switch3 = ctk.CTkSwitch(
##    master=root,
##    text="TradeCountMovingAverage_Delta%",
##    variable=switch_var3,
##    onvalue="on",
##    offvalue="off"
##)
##switch3.pack( anchor="w",pady = 5,padx  = 70)

label0 = ctk.CTkLabel(tabview.tab("Graphs"), text = "Min%")
label0.place(x = 50,y = 170,anchor = ctk.N )

entryMin = ctk.CTkEntry(tabview.tab("Graphs"),placeholder_text = "0")
entryMin.place(x = 150,y = 170,anchor = ctk.N )

label1 = ctk.CTkLabel(tabview.tab("Graphs"), text = "Max%")
label1.place(x = 250,y = 170,anchor = ctk.N )

entryMax = ctk.CTkEntry(tabview.tab("Graphs"),placeholder_text = "100")
entryMax.place(x = 350,y = 170,anchor = ctk.N )

button = ctk.CTkButton(tabview.tab("Graphs"), text="ComputeData", command=Compute, width=150, height=30)
button.place(x = 250,y =205,anchor = ctk.N )

button = ctk.CTkButton(tabview.tab("Graphs"), text="StepCompute Prev", command=Compute, width=150, height=30)
button.place(x = 90,y =205,anchor = ctk.N )

button = ctk.CTkButton(tabview.tab("Graphs"), text="StepCompute Next", command=Compute, width=150, height=30)
button.place(x = 410,y =205,anchor = ctk.N )

errorLog = ctk.CTkLabel(tabview.tab("Graphs"), text = "...")
errorLog.place(x = 250,y =240,anchor = ctk.N )


label = ctk.CTkLabel(tabview.tab("Graphs"), text = "Delta(Open/Close)%")
label.place(x = 120,y = 270,anchor = ctk.N )

label = ctk.CTkLabel(tabview.tab("Graphs"), text = "Delta(High/Low)%")
label.place(x = 120,y = 300,anchor = ctk.N )

label = ctk.CTkLabel(tabview.tab("Graphs"), text = "Delta((N)MA/Close)%")
label.place(x = 120,y = 330,anchor = ctk.N )

label = ctk.CTkLabel(tabview.tab("Graphs"), text = "Delta((N)MA_Vol/Vol)%")
label.place(x = 120,y = 360,anchor = ctk.N )

label = ctk.CTkLabel(tabview.tab("Graphs"), text = "Log10(TakerMakerRatio)")
label.place(x = 120,y = 390,anchor = ctk.N )

label = ctk.CTkLabel(tabview.tab("Graphs"), text = "Delta( (N)MA_TradeCount/TradeCount )%")
label.place(x = 125,y = 420,anchor = ctk.N )


slider0 = ctk.CTkSlider(tabview.tab("Graphs"), from_=0, to=1)
slider0.place(x = 350,y =275,anchor = ctk.N )

slider1 = ctk.CTkSlider(tabview.tab("Graphs"), from_=0, to=1)
slider1.place(x = 350,y =305,anchor = ctk.N )

slider2 = ctk.CTkSlider(tabview.tab("Graphs"), from_=0, to=1)
slider2.place(x = 350,y =335,anchor = ctk.N )

slider3 = ctk.CTkSlider(tabview.tab("Graphs"), from_=0, to=1)
slider3.place(x = 350,y =365,anchor = ctk.N )

slider4 = ctk.CTkSlider(tabview.tab("Graphs"), from_=0, to=1)
slider4.place(x = 350,y =395,anchor = ctk.N )

slider5 = ctk.CTkSlider(tabview.tab("Graphs"), from_=0, to=1)
slider5.place(x = 350,y =425,anchor = ctk.N )


button = ctk.CTkButton(tabview.tab("Graphs"), text="Compute Similarity Graph", command=ComputeSimilarity, width=150, height=30)
button.place(x = 250,y =460 ,anchor = ctk.N )


label = ctk.CTkLabel(tabview.tab("Graphs"), text = "Class Size")
label.place(x = 120,y = 530,anchor = ctk.N )

entry = ctk.CTkEntry(tabview.tab("Graphs"),placeholder_text = "10")
entry.place(x = 250,y = 530,anchor = ctk.N )

button = ctk.CTkButton(tabview.tab("Graphs"), text="Compute Acumulation Charts", command=ComputeAcumulationChart, width=150, height=30)
button.place(x = 250,y =565 ,anchor = ctk.N )

##---------------------------------------------- NEURAL NET -------------------------------------------------##

def CreateNewModel():
    pass

def LoadModel():
    adress = os.getcwd() + "/NetworkModels/" + entryBatchSize.get()
    print(adress)
    if os.path.exists(adress):
        pass
    else:
        pass



def OpenModelFolder():
    pass


button = ctk.CTkButton(tabview.tab("tab 2"), text="Create New Model", command=CreateNewModel, width=130, height=30)
button.place(x = 250,y =5,anchor = ctk.N )


entryModelName = ctk.CTkEntry(tabview.tab("tab 2"),placeholder_text = "New_Model_Name")
entryModelName.place(x = 250,y = 40,anchor = ctk.N )

button = ctk.CTkButton(tabview.tab("tab 2"), text="Load Model", command=CreateNewModel, width=130, height=30)
button.place(x = 250,y =75,anchor = ctk.N )

button = ctk.CTkButton(tabview.tab("tab 2"), text="OpenModelFolder", command=OpenModelFolder, width=130, height=30)
button.place(x = 400,y =75,anchor = ctk.N )

labelStatus = ctk.CTkLabel(tabview.tab("tab 2"), text = "status: ---")
labelStatus.place(x = 100,y = 75,anchor = ctk.N )


entryModelName = ctk.CTkEntry(tabview.tab("tab 2"),placeholder_text = "Model_Name.h5")
entryModelName.place(x = 100,y = 110,anchor = ctk.N )

entryBatchSize = ctk.CTkEntry(tabview.tab("tab 2"),placeholder_text = "BatchSize ")
entryBatchSize.place(x = 250,y = 110,anchor = ctk.N )

entryEpochs = ctk.CTkEntry(tabview.tab("tab 2"),placeholder_text = "Epochs")
entryEpochs.place(x = 400,y = 110,anchor = ctk.N )


entryLR = ctk.CTkEntry(tabview.tab("tab 2"),placeholder_text = "LearninRate")
entryLR.place(x = 250,y = 145,anchor = ctk.N )

dropdownModelType = ctk.CTkComboBox(tabview.tab("tab 2"), values=["MacroData", "SubData", "EuclidModel"])
dropdownModelType.set("EuclidModel")  
dropdownModelType.place(x =100,y = 145,anchor = ctk.N )


root.mainloop()
