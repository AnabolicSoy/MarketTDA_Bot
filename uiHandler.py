import os
import traceback
from tkinter import messagebox

import customtkinter as ctk



baseAdress = os.getcwd()

ctk.set_appearance_mode("dark")  
ctk.set_default_color_theme("blue")  

def showError(errorType, error, trace): # Tk calls this when a button raises, by default the error only goes to the console

    traceback.print_exception(errorType, error, trace)

    explained = errorType in (ValueError, ConnectionError)   # raised by this program with a sentence, the type of the others helps to find them

    messagebox.showerror("Market Oracle", str(error) if explained else f"{errorType.__name__}: {error}")


def confirm(question):

    return messagebox.askyesno("Market Oracle", question, default = "no", icon = "warning")


def setButtonState(root, state): # "normal" or "disabled"

    for widget in root.winfo_children():
        if isinstance(widget, ctk.CTkButton):
            widget.configure(state = state)


def createUI(_importRawDataFnc,_processRawData,_addRawData,_printMetaData,_printProcData,_printRawData, _debugFunc1, _debugFunc2,_debugFunc3,_predict,_updateAndPredict,_pastPredictions):

    root = ctk.CTk()
    root.report_callback_exception = showError

    scale = root.winfo_screenwidth() / 1440

    if scale < 1:   # the window can not be resized, a small screen would cut the last column
        ctk.set_window_scaling(scale)   # the window takes a second to get its size after this
        ctk.set_widget_scaling(scale)

    root.title("Market Oracle")
    root.geometry("1440x720+0+0")   # Windows opens each window further from the corner , the last column would be outside a small screen


    btn_Debug_1 = ctk.CTkButton(root,text = " Debug 1 ", command = _debugFunc1,width = 170, height = 32)
    btn_Debug_2 = ctk.CTkButton(root,text = " Debug 2 ", command = _debugFunc2,width = 170, height = 32)
    btn_Debug_3 = ctk.CTkButton(root,text = " Debug 3 ", command = _debugFunc3,width = 170, height = 32)

    btn_Debug_1.place(relx = 0.05, rely = 0.35)
    btn_Debug_2.place(relx = 0.05, rely = 0.40)
    btn_Debug_3.place(relx = 0.05, rely = 0.45)

    
    btn_ImportData = ctk.CTkButton(root,text = "Clear and Import Raw Data",command = _importRawDataFnc, width = 170, height = 32)
    btn_ImportData.place(relx = 0.05, rely = 0.05)
    
    btn_ProcessRawData= ctk.CTkButton(root,text = "Clear and Process Raw Data",command = _processRawData, width = 170, height = 32)
    btn_ProcessRawData.place(relx = 0.05, rely = 0.1)

    btn_AddImportData = ctk.CTkButton(root,text = "Add Raw Data",command = _addRawData, width = 170, height = 32)
    btn_AddImportData.place(relx = 0.05, rely = 0.15)

    btn_Predict = ctk.CTkButton(root,text = "Predict Next Candle",command = _predict, width = 170, height = 32)
    btn_Predict.place(relx = 0.05, rely = 0.2)






    btn_ProcessRawData= ctk.CTkButton(root,text = "Print Meta Data",command = _printMetaData, width = 160, height = 32)
    btn_ProcessRawData.place(relx = 0.25, rely = 0.05)

    btn_ProcessRawData= ctk.CTkButton(root,text = "Print Raw Data",command = _printRawData, width = 160, height = 32)
    btn_ProcessRawData.place(relx = 0.25, rely = 0.1)

    btn_ProcessRawData= ctk.CTkButton(root,text = "Print Processed Data",command = _printProcData, width = 160, height = 32)
    btn_ProcessRawData.place(relx = 0.25, rely = 0.15)

    btn_UpdateAndPredict = ctk.CTkButton(root,text = "Update and Predict",command = _updateAndPredict, width = 160, height = 32 ,
                                         fg_color = "#1B6E3C" , hover_color = "#145430")   # green, it does everything and is the one to press first
    btn_UpdateAndPredict.place(relx = 0.25, rely = 0.2)

    btn_PastPredictions = ctk.CTkButton(root,text = "Past Predictions",command = _pastPredictions, width = 160, height = 32)
    btn_PastPredictions.place(relx = 0.40, rely = 0.46)   # below the predictions

    check_KeepUpdated = ctk.CTkCheckBox(root,text = "Keep predictions updated", width = 200, height = 32)   # the same as the button above , by itself
    check_KeepUpdated.place(relx = 0.25, rely = 0.3)

    label_UpdateFailed = ctk.CTkLabel(root, text = "" , height = 32)
    label_UpdateFailed.place(relx = 0.25, rely = 0.35)



    label_15m = ctk.CTkLabel(root, text = " 15-min data " , width = 256,height = 32)
    label_15m.place(relx = 0.40, rely = 0.02)

    frame_15m_data = ctk.CTkFrame(root,width = 272,height = 120)
    frame_15m_data.place(relx = 0.40,rely = 0.05)

    label_LastDataUpdate_15m = ctk.CTkLabel(frame_15m_data, text = " Last Data Update : --- " , width = 256,height = 32)
    label_LastDataUpdate_15m.place(relx = 0.0, rely = 0.15)
    
    label_RawDataCount_15m   = ctk.CTkLabel(frame_15m_data, text = " Raw Data Count (days) : --- " , width = 256,height = 32)
    label_RawDataCount_15m.place(relx = 0.0, rely = 0.40)
    
    label_ProcessedDataCount_15m   = ctk.CTkLabel(frame_15m_data, text = " Processed Data Count (days) : --- " , width = 256,height = 32)
    label_ProcessedDataCount_15m.place(relx = 0.0, rely = 0.65)    
    
    label_1h = ctk.CTkLabel(root, text = " 1h data " , width = 256,height = 32)
    label_1h.place(relx = 0.60, rely = 0.02)

    frame_1h_data = ctk.CTkFrame(root,width = 272,height = 120)
    frame_1h_data.place(relx = 0.60,rely = 0.05)

    label_LastDataUpdate_1h = ctk.CTkLabel(frame_1h_data, text = " Last Data Update : --- " , width = 256,height = 32)
    label_LastDataUpdate_1h.place(relx = 0.0, rely = 0.15)
    
    label_RawDataCount_1h   = ctk.CTkLabel(frame_1h_data, text = " Raw Data Count (days) : --- " , width = 256,height = 32)
    label_RawDataCount_1h.place(relx = 0.0, rely = 0.40)
    
    label_ProcessedDataCount_1h   = ctk.CTkLabel(frame_1h_data, text = " Processed Data Count (days) : --- " , width = 256,height = 32)
    label_ProcessedDataCount_1h.place(relx = 0.0, rely = 0.65)

    label_1d = ctk.CTkLabel(root, text = " 1d data " , width = 256,height = 32)
    label_1d.place(relx = 0.80, rely = 0.02)

    frame_1d_data = ctk.CTkFrame(root,width = 272,height = 120)
    frame_1d_data.place(relx = 0.80,rely = 0.05)

    label_LastDataUpdate_1d = ctk.CTkLabel(frame_1d_data, text = " Last Data Update : --- " , width = 256,height = 32)
    label_LastDataUpdate_1d.place(relx = 0.0, rely = 0.15)
    
    label_RawDataCount_1d   = ctk.CTkLabel(frame_1d_data, text = " Raw Data Count (days) : --- " , width = 256,height = 32)
    label_RawDataCount_1d.place(relx = 0.0, rely = 0.40)
    
    label_ProcessedDataCount_1d   = ctk.CTkLabel(frame_1d_data, text = " Processed Data Count : --- " , width = 256,height = 32)
    label_ProcessedDataCount_1d.place(relx = 0.0, rely = 0.65)



    label_Prediction = {}   # by interval : candle, range, limits of the price and, only for 1h, price change and a note below the frame

    for interval,title,relx,lineCount in [("15m","next 15m candle",0.40,3),("1h","next 1h candle",0.60,4),("1d","next 24 hours",0.80,3)]:

        label_NextCandle = ctk.CTkLabel(root, text = f" {title} " , width = 256,height = 32)
        label_NextCandle.place(relx = relx, rely = 0.24)

        frame_Prediction = ctk.CTkFrame(root,width = 272,height = 120)
        frame_Prediction.place(relx = relx,rely = 0.27)

        label_Prediction[interval] = [ ctk.CTkLabel(frame_Prediction, text = "" , width = 256,height = 28) for _ in range(lineCount) ]

        for label,rely in zip(label_Prediction[interval],[0.03,0.265,0.5,0.735]):
            label.place(relx = 0.0, rely = rely)

    label_Note = ctk.CTkLabel(root, text = "" , width = 272,height = 32)
    label_Note.place(relx = 0.60, rely = 0.44)
    label_Prediction["1h"].append(label_Note)

    label_News = ctk.CTkLabel(root, text = "" , height = 32 , text_color = "orange")
    label_News.place(relx = 0.40, rely = 0.51)



    label_LastDataUpdate = [label_LastDataUpdate_1d , label_LastDataUpdate_1h ,label_LastDataUpdate_15m ]
    label_RawDataCount = [label_RawDataCount_1d, label_RawDataCount_1h ,label_RawDataCount_15m ]
    label_ProcessedDataCount = [label_ProcessedDataCount_1d , label_ProcessedDataCount_1h ,label_ProcessedDataCount_15m ]



    options1 = ["all","1d","1h","15m"]

    dropdown_TimeInterval = ctk.CTkComboBox(root, values = options1 , width = 160 ,height = 32 , state = "readonly")   # there are no other intervals to write
    dropdown_TimeInterval.set(options1[0])   # otherwise it starts empty
    dropdown_TimeInterval.place(relx = 0.05,rely = 0.25)
    


    options2 = ["50 days","100 days","300 days","1000 days"]

    dropdown_dataAmount = ctk.CTkComboBox(root, values = options2 , width = 160 ,height = 32)
    dropdown_dataAmount.place(relx = 0.05,rely = 0.3)

    for text,rely in [("interval to add or print",0.25),("days to download",0.3)]:
        ctk.CTkLabel(root, text = text , height = 32).place(relx = 0.17,rely = rely)

    root.resizable(False, False)

    return root , label_LastDataUpdate , label_RawDataCount , label_ProcessedDataCount , dropdown_TimeInterval , dropdown_dataAmount , check_KeepUpdated , label_UpdateFailed , label_News , label_Prediction


print(" > initialize UI Handler ")