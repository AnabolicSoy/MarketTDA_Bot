
from tkinter import LAST
import requests as req


from datetime import datetime

import sqlite3 as sql
import openpyxl as opx

import json

import os 



baseAdress = os.getcwd()

dataBase = sql.connect(baseAdress + '/SQLite/mainData')

cursor = dataBase.cursor()

xlFileAdr = os.getcwd() + "/ExcelData/excelDataMain.xlsx" 

## SQLite -------------------------------------- WPI

def startupSQLiteDataSources():

    dataBase = sql.connect(baseAdress + '/SQLite/mainData')

    cursor_ = dataBase.cursor()

    if cursor_.execute("SELECT name FROM sqlite_master WHERE name='rawData_1d_s'").fetchone() is None:


         # SPOT
         cursor_.execute("CREATE TABLE rawData_1d_s(open,high,low,close,volume,tradeCount,takerVolume)")

         cursor_.execute("CREATE TABLE rawData_1d_meta_s(lastUpdateDate,lastEndTime,rawDataCount,processedDataCount)")


         cursor_.execute("CREATE TABLE proc_Ord0_Data_1d_s(DHL,DOC,DHO,DLC,DV,DVM7,DVM25,DVM50,DVM100,DVM200,DTMR,DTMRMA7,DTMRMA14,DTMRMA21,DP,DTC)")
         
         cursor_.execute("CREATE TABLE proc_Ord1_Data_1d_s(AVPT,PCPT,DHOLC,DHLOC,DPAT7MA30MA,DAAT7MA30MA,EDP)")

         cursor_.execute("CREATE TABLE secondOrderDelta_1d_s(close_SOD,volume_SOD,tradeCount_SOD,makerVolume_SOD)")

         cursor_.execute("CREATE TABLE operatorAnalysis_1d_s(OpA_1,OpA_2,OpA_3)")
         

         
         cursor_.execute("CREATE TABLE rawData_1h_s(open,high,low,close,volume,tradeCount,takerVolume)")

         cursor_.execute("CREATE TABLE rawData_1h_meta_s(lastUpdateDate,lastEndTime,rawDataCount,processedDataCount)")


         cursor_.execute("CREATE TABLE proc_Ord0_Data_1h_s(DHL,DOC,DHO,DLC,DV,DVM8,DTMR,DTMRMA8,DP,DTC)")

         cursor_.execute("CREATE TABLE proc_Ord1_Data_1h_s(AVPT,PCPT,DHOLC,DHLOC,DPAT7MA30MA,DAAT7MA30MA,EDP)")

         cursor_.execute("CREATE TABLE secondOrderDelta_1h_s(close_SOD,volume_SOD,tradeCount_SOD,makerVolume_SOD)")

         cursor_.execute("CREATE TABLE operatorAnalysis_1h_s(OpA_1,OpA_2,OpA_3)")
         
         cursor_.execute("CREATE TABLE nestedVertexComputation_1h_15min_s(VTM,VTV,VTM_VTV_Delta)")



         cursor_.execute("CREATE TABLE rawData_15m_s(open,high,low,close,volume,tradeCount,takerVolume)")

         cursor_.execute("CREATE TABLE rawData_15m_meta_s(lastUpdateDate,lastEndTime,rawDataCount,processedDataCount)")
      
         
         cursor_.execute("CREATE TABLE proc_Ord0_Data_15m_s(DHL,DOC,DHO,DLC,DV,DTMR,DP,DTC)")

         cursor_.execute("CREATE TABLE proc_Ord1_Data_15m_s(AVPT,PCPT,DHOLC,DHLOC,DPAT7MA30MA,DAAT7MA30MA,EDP)")

         cursor_.execute("CREATE TABLE secondOrderDelta_15m_s(close_SOD,volume_SOD,tradeCount_SOD,makerVolume_SOD)")

         cursor_.execute("CREATE TABLE operatorAnalysis_15m_s(OpA_1,OpA_2,OpA_3)")



         cursor_.execute("""
            INSERT INTO rawData_1d_meta_s VALUES
                ('01-12-2025', 0, 0,0)
             """)
         cursor_.execute("""
            INSERT INTO rawData_1h_meta_s VALUES
                ('01-12-2025', 0, 0,0)
             """)
         cursor_.execute("""
            INSERT INTO rawData_15m_meta_s VALUES
                ('01-12-2025', 0, 0,0)
             """)

         # FUTURES
         cursor_.execute("CREATE TABLE rawData_1d_f(open,high,low,close,volume,tradeCount,takerVolume)")

         cursor_.execute("CREATE TABLE rawData_1d_meta_f(lastUpdateDate,lastEndTime,rawDataCount,processedDataCount)")

         cursor_.execute("CREATE TABLE proc_Ord0_Data_1d_f(DHL,DOC,DHO,DLC,DV,DVM7,DVM25,DVM50,DVM100,DVM200,DTMR,DTMRMA7,DTMRMA14,DTMRMA21)")


         cursor_.execute("CREATE TABLE rawData_1h_f(open,high,low,close,volume,tradeCount,takerVolume)")

         cursor_.execute("CREATE TABLE rawData_1h_meta_f(lastUpdateDate,lastEndTime,rawDataCount,processedDataCount)")

         cursor_.execute("CREATE TABLE proc_Ord0_Data_1h_f(DHL,DOC,DHO,DLC,DV,DVM8,DTMR,DTMRMA8)")


         cursor_.execute("CREATE TABLE rawData_15m_f(open,high,low,close,volume,tradeCount,takerVolume)")

         cursor_.execute("CREATE TABLE rawData_15m_meta_f(lastUpdateDate,lastEndTime,rawDataCount,processedDataCount)")

         cursor_.execute("CREATE TABLE proc_Ord0_Data_15m_f(DHL,DOC,DHO,DLC,DV,DTMR)")


         cursor_.execute("""
            INSERT INTO rawData_1d_meta_f VALUES
                ('01-12-2025', 0, 0,0)
             """)
         cursor_.execute("""
            INSERT INTO rawData_1h_meta_f VALUES
                ('01-12-2025', 0, 0,0)
             """)
         cursor_.execute("""
            INSERT INTO rawData_15m_meta_f VALUES
                ('01-12-2025', 0, 0,0)
             """)


         cursor_.execute("CREATE TABLE meta_PDD_1d(lastUpdateDate,dataCount)")

         cursor_.execute("CREATE TABLE persistenceDistance_1d(aproxBottleneckDistance,wassersteinDistance_1,wassersteinDistance_2)")

         cursor_.execute("CREATE TABLE meta_PDD_1w(lastUpdateDate,dataCount)")

         cursor_.execute("CREATE TABLE persistenceDistance_1w(aproxBottleneckDistance,wassersteinDistance_1,wassersteinDistance_2)")

         
         cursor_.execute("""
            INSERT INTO meta_PDD_1d VALUES
                ('01-12-2025', 0)
             """)    
         cursor_.execute("""
            INSERT INTO meta_PDD_1w VALUES
                ('01-12-2025', 0)
             """)

         dataBase.commit()

         print("Creating SQL tables")
    else:
         print("SQL main tables already exist")  # startupSQLiteDataSources




## BINANCE API -------------------------------------- WPI


def ImportRawData( dataAmount , time_interval , spot_true_futures_false): #,lastEndTime_15m, lastEndTime_1h, lastEndTime_1d):
            
        print("getBTC data from API")

        if time_interval == "1h":
           dataAmount *= 24

        elif time_interval == "15m":
           dataAmount *= 96


        print("dataAmount " + str(dataAmount))
        print("time_interval " + str(time_interval))
        
        params0 = ""

        if dataAmount > 1000:
            params0 = {
                'symbol': 'BTCUSDT',
                'interval': time_interval,
                'limit': 1000 # max 1000
            }
        

        else:
            params0 = {
                'symbol': 'BTCUSDT',
                'interval': time_interval,
                'limit': dataAmount  # max 1000
            }

        url_futures = 'https://fapi.binance.com/fapi/v1/klines'
        url_spot = 'https://fapi.binance.com/fapi/v1/klines'
        url_select = ''

        if spot_true_futures_false == True:
            url_select = url_spot
        else:
            url_select = url_futures

        response = req.get(url_select, params=params0)

        main_DataArray = json.loads(response.content)

        lastEndTime = main_DataArray[0][0]

        print("----------------------------------")
        print("batch size = " + str(len(main_DataArray)))
        print("Last End Time " + str(lastEndTime) )       
        print("cycle 0")

        cycleCounts = (dataAmount - len(main_DataArray))/1000
        
        lastAmount = 0

        if cycleCounts < 1:
            lastAmount = dataAmount - len(main_DataArray)
            cycleCounts = 0
        else:
            cycleCounts = float.__floor__(cycleCounts)
            lastAmount = dataAmount - 1000*(cycleCounts+1) 

      
        print ( "lastAmount " + str(lastAmount ) )
        print ( "cycleCounts " + str(cycleCounts) )



        for x in range(cycleCounts):
            print("----------------------------------")

            params1 = {
                'symbol': 'BTCUSDT',
                'interval': time_interval,
                'limit': 1000,
                'endTime' : lastEndTime
            }

            response = req.get('https://api.binance.com/api/v3/klines', params=params1)
            sub_DataArray= json.loads(response.content)     
            
            lastEndTime = sub_DataArray[0][0]

            main_DataArray = sub_DataArray + main_DataArray
            print("----------------------------------")
            print("batch size = " + str(len(sub_DataArray)))
            print("Last End Time " + str(lastEndTime) )
            print("cycle " + str(x))

        

        if lastAmount > 0:
            print ("---------------- Last Cycle  ------------------")
            params1 = {
                'symbol': 'BTCUSDT',
                'interval': time_interval,
                'limit': lastAmount,
                'endTime' : lastEndTime
            }

            response = req.get('https://api.binance.com/api/v3/klines', params=params1)
            sub_DataArray= json.loads(response.content)     
            
            lastEndTime = sub_DataArray[0][0]

            main_DataArray = sub_DataArray + main_DataArray
            print("----------------------------------")
            print("batch size = " + str(len(sub_DataArray)))
            print("Last End Time " + str(lastEndTime) )
            
        tempArray = []

        for x in range( main_DataArray.__len__()): 

             tempArray.append( [ main_DataArray[x][1],main_DataArray[x][2],main_DataArray[x][3], main_DataArray[x][4], main_DataArray[x][5], main_DataArray[x][8], main_DataArray[x][9] ] ) 
                     # ( open , high , low , close , volume , trade count , taker volume )


        if spot_true_futures_false:

            if time_interval == "1d":
                AddData2DArray_SQL("rawData_1d_s",tempArray)

            elif time_interval == "1h":
                AddData2DArray_SQL("rawData_1h_s",tempArray)

            elif time_interval == "15m":
                AddData2DArray_SQL("rawData_15m_s",tempArray)
        
            else:
                print("------- ERROR IN INPUT FORMAT----------")
        else:
            if time_interval == "1d":
                AddData2DArray_SQL("rawData_1d_f",tempArray)

            elif time_interval == "1h":
                AddData2DArray_SQL("rawData_1h_f",tempArray)

            elif time_interval == "15m":
                AddData2DArray_SQL("rawData_15m_f",tempArray)
        
            else:
                print("------- ERROR IN INPUT FORMAT----------")
        
        print("----------------------------------")
        
        print()  # ImportRawData


def UpdateRawData( lastEndTime_15m,lastEndTime_1h,lastEndTime_1d ):
        
        interval = '1h'

        for x in range(3):
            
            if x == 0:
                interval = '1d'
            elif x == 1:
                interval = '1h'
            elif x == 2:
                interval = '15m'

            print("getBTC data from API")
        
            params0 = {
                'symbol': 'BTCUSDT',
                'interval': interval,
                'limit': 1000  # max 1000
            }

            response = req.get('https://api.binance.com/api/v3/klines', params=params0)

            main_DataArray = json.loads(response.content)

            lastEndTime = main_DataArray[0][0]

            print("----------------------------------")
            print("batch size = " + str(len(main_DataArray)))
            print("Last End Time " + str(lastEndTime) )       
            print("cycle 0")

            lastBatchLength = len(main_DataArray )

            cycleCount = 0

            while len(main_DataArray ) != 0 : 


                params1 = {
                    'symbol': 'BTCUSDT',
                    'interval': interval,
                    'limit': 1000,
                    'endTime' : lastEndTime
                }

                response = req.get('https://api.binance.com/api/v3/klines', params=params1)

                sub_DataArray= json.loads(response.content)     
            
                lastEndTime = sub_DataArray[0][0]

                main_DataArray = sub_DataArray + main_DataArray

                lastBatchLength = len(sub_DataArray)

                cycleCount += 1

                print("----------------------------------")
                print("batch size = " + str(len(sub_DataArray)))
                print("Last End Time " + str(lastEndTime) )
                print("cycle " + str(cycleCount))

            print("----------------------------------")

            tempArray = []

            for x in range( main_DataArray.__len__()): 

                 tempArray.append( [ main_DataArray[x][1],main_DataArray[x][2],main_DataArray[x][3], main_DataArray[x][4], main_DataArray[x][5], main_DataArray[x][8], main_DataArray[x][9] ] ) 
                         # ( open , high , low , close , volume , trade count , taker volume )

            if x == 0:
                AddData2DArray_SQL("rawData_1d_s",tempArray)
            elif x == 1:
                AddData2DArray_SQL("rawData_1h_s",tempArray)
            elif x == 2:
                AddData2DArray_SQL("rawData_15m_s",tempArray)

            if x > 2:
                break  # UpdateRawData


## CoinGekoAPI ------------------------  WIP

BASE_URL = "https://api.coingecko.com/api/v3"

def coinGeko_VolData():

    endpoint = f"{BASE_URL}/coins/bitcoin/market_chart"
    params = {
        "vs_currency": "usd",
        "days": 100,
        "interval": "daily"
    }
    
    response = req.get(endpoint, params=params)
    if response.status_code != 200:
        raise Exception(f"Error fetching data: {response.status_code}, {response.text}")

    data= json.loads(response.content)     

    return_MCap = []
    return_TotalVol = []
    
    for x in range(len( data['market_caps'] )):
        
        return_MCap.append(data['market_caps'][x][1])

        return_TotalVol.append(data['total_volumes'][x][1])

    return return_MCap,return_TotalVol  # coinGeko_VolData

## SQLite Command Functions ------------------------  WIP

def AddData2DArray_SQL(libraryName,data):

        print (" AddData --- start ")
        
        num_cols = len(data[0])
        placeholders = ",".join( ["?"] * num_cols )

        sql = f"INSERT INTO {libraryName} VALUES ({placeholders})"
        cursor.executemany(sql, data)
        dataBase.commit()
        
        print (" AddData --- end")  # AddData2DArray_SQL


def GetDataArray_SQL(libraryName,cols_str): # cols_str format : " col_1 , col_2 , col_3 "

    print (" GetData --- start")

    sql = f"SELECT {cols_str} FROM {libraryName}"

    cursor.execute(sql)

    res = cursor.fetchall()

    print (" GetData --- end")

    return res  # GetDataArray_SQL


def GetDataArray_SQL_AllCols(libraryName): 

    #print (" GetData --- start")

    sql = f"SELECT * FROM {libraryName}"

    cursor.execute(sql)

    res = cursor.fetchall()

    print (" Get Data --- " + str(libraryName) + " --- len : " + str(len(res)) )

    #print (" GetData --- end")

    return res  # GetDataArray_SQL_AllCols


def DeleteLibrary_SQL(libraryName):

    print (" DelData --- start")

    sql = f"DELETE FROM {libraryName}"

    cursor.execute(sql)

    dataBase.commit()

    print (" DelData --- end")  # DeleteLibrary_SQL

## Excel API ---------------------------------------- WPI

def GetExcelDataCell(sheetName,row,col):
    wb = opx.load_workbook(xlFileAdr) 
    sheet = wb[sheetName]

    wb.close()  # GetExcelDataCell

def GetExcelDataRow(sheetName,row,col_Start):
    wb = opx.load_workbook(xlFileAdr) 
    sheet = wb[sheetName]

    wb.close()  # GetExcelDataRow

def GetExcelDataCol(sheetName,row_Start):
    wb = opx.load_workbook(xlFileAdr) 
    sheet = wb[sheetName]

    wb.close()  # GetExcelDataCol

def GetExcelDataTable(sheetName,row_Start,col_Start):
    wb = opx.load_workbook(xlFileAdr) 
    sheet = wb[sheetName]

    wb.close()  # GetExcelDataTable

def WriteExcelDataCell(sheetName,row,col,data):
    wb = opx.load_workbook(xlFileAdr) 
    sheet = wb[sheetName]

    wb.close()  # WriteExcelDataCell

def WriteExcelRow(sheetName,row,col_Start,data):
    wb = opx.load_workbook(xlFileAdr) 
    sheet = wb[sheetName]

    wb.close()  # WriteExcelRow

def WriteExcelCol(sheetName,row_Start,col,data):
    wb = opx.load_workbook(xlFileAdr) 
    sheet = wb[sheetName]

    wb.close()  # WriteExcelCol

def WriteExcelTable(sheetName,row_Start,col_Start,data):
     
    wb = opx.load_workbook(xlFileAdr) 
    sheet = wb[sheetName]

    wb.close()  # WriteExcelTable
 


def ClearExcelSheet(sheetName):
    
    wb = opx.load_workbook(xlFileAdr) 
    sheet = wb[sheetName]

    sheet.delete_rows(1,int(sheet.max_row))
    wb.save(xlFileAdr)
    wb.close()  # ClearExcelSheet

def ExcelDataDebug(array):

    ClearExcelSheet("data_Debug")

    print(" --- ExcelDataDebug --- ")

    wb = opx.load_workbook(xlFileAdr) 
    sheet = wb["data_Debug"]

    count = 0

    for row in array:
        print(row)
        if(count != 0):
            sheet.append(row)
        count += 1

    wb.save(xlFileAdr)
    wb.close()  # ExcelDataDebug


startupSQLiteDataSources()


print(" > initialize Data Source Handler ")


