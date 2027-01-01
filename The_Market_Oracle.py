import os

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS","1")   # before numpy. More threads reserve 700 MB and the window is not faster

import uiHandler as uih

import dataSourceHandler as dsh
import dataProcessingModule as dpm
import clusterAnalysisModule as cam

import TopologyModule as tpm

import NeuralNetModule as nnm

from contextlib import contextmanager
from datetime import datetime,timezone
from functools import partial
from importlib import import_module
from threading import Thread

import gc
import sqlite3 as sql
import traceback

import numpy as np

INTERVALS = ['1d','1h','15m']  # same order as the label arrays in uiHandler

def SelectedDays(): # chosen from the list or written

    days = str(dropdown_Amount.get()).strip(" days")

    if not days.isdecimal() or int(days) == 0:
        raise ValueError("write the number of days, such as 200 days")

    return int(days)


def SelectedIntervals():

    interval = str(dropdown_TimeInterval.get())

    return INTERVALS if interval == "all" else [interval]


@contextmanager
def LongJob(): # gives a function to call often during the job, so that the window answers. The buttons are disabled

    with dsh.OnlyThisProgram(): # another window could be changing the same tables

        with BusyWindow() as KeepAlive:
            yield KeepAlive


@contextmanager
def BusyWindow(): # the window during a long job

    closeRequested = []

    def KeepAlive():

        rootUI.update()

        if closeRequested:
            raise SystemExit  # ends the program

    rootUI.protocol("WM_DELETE_WINDOW", lambda: closeRequested.append(True))
    uih.setButtonState(rootUI,"disabled")

    previousOnRows = dsh.onRows
    dsh.onRows = KeepAlive  # reading or storing a whole table can take seconds

    try:
        yield KeepAlive
        KeepAlive()  # the clicks of the last step, while the buttons are still disabled
    finally:
        dsh.onRows = previousOnRows
        rootUI.protocol("WM_DELETE_WINDOW", CloseWindow)
        uih.setButtonState(rootUI,"normal")
        UpdateUI() # Busy Window


def InBackground(function,KeepAlive): # the same function, but the window answers until it returns. It can not use the data base

    def Call(*args):

        outcome = {}

        def Run():

            try:
                outcome['answer'] = function(*args)
            except Exception as error:
                outcome['error'] = error

        thread = Thread(target = Run, daemon = True)  # closing the window does not wait for it
        thread.start()

        while thread.is_alive():
            KeepAlive()
            thread.join(0.05)

        if 'error' in outcome:
            raise outcome['error']

        return outcome['answer']

    return Call


def LoadPackagesEarly(): # while the window waits for the first press, which would be 4 seconds longer

    def Load():

        try:
            tpm.LoadPackages()
        except Exception: # the press that needs them says what is wrong
            pass

    Thread(target = Load, daemon = True).start() # closing the window does not wait for it


def RunImport(importFunction,intervals,days = None): # importFunction : dsh.ImportRawData or dsh.UpdateRawData , days : the chosen ones if None

    with LongJob() as KeepAlive:

        def ShowProgress(interval,count):

            lb_lastUpdate[INTERVALS.index(interval)].configure(text = f" Downloading : {count} candles ")

            KeepAlive()  # between pages, nothing was stored yet

        previousOnPage,previousGetBinance = dsh.onPage,dsh.GetBinance
        dsh.onPage = ShowProgress
        dsh.GetBinance = InBackground(dsh.GetBinance,KeepAlive)

        try:
            importFunction(days or SelectedDays(), intervals, True)
            dsh.ReadRunningCandle()
        except dsh.Refused as error:
            raise ConnectionError(f"{error}. The stored candles did not change") from error
        except dsh.req.exceptions.SSLError as error: # a ConnectionError too, but the internet works
            raise ConnectionError("The connection to Binance is not secure, check the date of the computer and if an antivirus or this network opens the connections. The stored candles did not change") from error
        except (dsh.req.ConnectionError, dsh.req.Timeout) as error:
            raise ConnectionError("Binance did not answer, check the internet connection. The stored candles did not change") from error
        except dsh.req.HTTPError as error: # after trying again, unless it is no use
            status = error.response.status_code if error.response is not None else 0
            if status != 429 and status < 500:
                raise
            raise ConnectionError(f"Binance is busy ({status}), try again later. The stored candles did not change") from error
        except dsh.req.RequestException as error: # damaged, or a web page instead of the data
            raise ConnectionError("The answer was not the one of Binance, this network can be asking for a login in the browser. The stored candles did not change") from error
        finally:
            dsh.onPage,dsh.GetBinance = previousOnPage,previousGetBinance # Run Import


def AddData():
    
    print("Add Data --- Start")
    
    RunImport(dsh.UpdateRawData, SelectedIntervals())
    
    print("Add Data --- End") #Add Data


def ImportAllData():

    days = SelectedDays()
    storedDays = int(max( dsh.GetRawDataSummary(interval, True)['rawDays'] for interval in INTERVALS ))

    if storedDays > days and not uih.confirm(f"This replaces the {storedDays} days of candles that are stored by the last {days} days. Continue?"):
        return

    print("Import and Clear Data --- Start")

    RunImport(dsh.ImportRawData, INTERVALS)
    
    print("Import and Clear Data --- End") #Import All Data



ZERO_ORDER_INDICATORS = { '1d' : dpm.ZeroOrderIndicators_1d , '1h' : dpm.ZeroOrderIndicators_1h , '15m' : dpm.ZeroOrderIndicators_15m }


PROCESSED_TABLES = ("proc_Ord0_Data","proc_Ord1_Data","secondOrderDelta","operatorAnalysis")   # of each interval , one row per candle


def ClearProcessedData(KeepAlive): # before any step, so a failure leaves empty tables and not old results

    for interval in INTERVALS:
        for table in PROCESSED_TABLES:
            dsh.DeleteLibrary_SQL(f"{table}_{interval}_s")
            KeepAlive()

    dsh.DeleteLibrary_SQL("nestedVertexComputation_1h_15min_s")
    KeepAlive()

    for period in tpm.PERIODS:
        dsh.DeleteLibrary_SQL(f"persistenceDistance_{period}")
        dsh.SetPersistenceMeta_SQL(period,datetime.now().strftime("%d-%m-%Y"),0)
        KeepAlive()


def IndicatorRows(interval,KeepAlive,last = None): # of each table in PROCESSED_TABLES , last : number of candles , None for all

    def Compute(function,*args): # with years of candles each one takes seconds

        return InBackground(function,KeepAlive)(*args)

    rawData = dsh.GetDataArray_SQL(f"rawData_{interval}_s","*",last)

    zeroOrder = Compute(ZERO_ORDER_INDICATORS[interval],rawData)
    zeroRows = list(zip(*zeroOrder))

    KeepAlive()

    firstOrder = Compute(dpm.FirstOrderIndicators,rawData,*zeroOrder[:5])   # DHL,DOC,DHO,DLC,DV
    secondOrder = Compute(dpm.secondOrderDelta,rawData)

    KeepAlive()

    stateArrays = Compute(dpm.operatorAnalysis,zeroRows,*firstOrder[:2],interval)   # avgVolPerTrade,priceChangePerTrade
    operators = [ [ state[0][0] for state in states ] for states in stateArrays ]

    return [ zeroRows , list(zip(*firstOrder)) , list(zip(*secondOrder)) , list(zip(*operators)) ]


def ProcessInterval(interval,KeepAlive = lambda: None): # adds to the tables, clear them first

    print(f"ProcessInterval --- {interval}")

    if not HasCandles(interval): # "Add Raw Data" can import a single interval
        print(" No Data ")
        return

    for table,rows in zip(PROCESSED_TABLES,IndicatorRows(interval,KeepAlive)):
        dsh.AddData2DArray_SQL(f"{table}_{interval}_s",rows)


def OpenTimes(interval,since = 0,last = None):

    return [ row[0] for row in dsh.GetDataArray_SQL(f"rawData_{interval}_s WHERE openTime >= {since}","openTime",last) ]


def HasCandles(interval):

    return dsh.GetDataArray_SQL(f"rawData_{interval}_s","MAX(openTime)")[0][0] is not None  # without reading all of them


def RequireCandles(intervals): # at least one of them has candles

    if not any(HasCandles(interval) for interval in intervals):
        raise ValueError(f"there are no {' or '.join(intervals)} candles, import data first")


def NestedVertexRows(KeepAlive,last = None): # last : number of 1h candles , None for all

    openTimes_1h = OpenTimes('1h',last = last)
    openTimes_15m = OpenTimes('15m',since = min(openTimes_1h,default = 0))

    return list(zip(*InBackground(dpm.nestedVertexComputation_1h_to_15m,KeepAlive)(
        dsh.GetDataArray_SQL("proc_Ord0_Data_1h_s","*",len(openTimes_1h)) , openTimes_1h ,
        dsh.GetDataArray_SQL("proc_Ord0_Data_15m_s","*",len(openTimes_15m)) , openTimes_15m )))


def ProcessNestedVertex(KeepAlive):

    dsh.AddData2DArray_SQL("nestedVertexComputation_1h_15min_s",NestedVertexRows(KeepAlive))


HISTORY = 200   # candles that the longest average needs
CHECKED = 100   # stored rows that are calculated again with the new ones , to see if they are of the same candles and the program did not change


def AddNewRows(KeepAlive): # of the candles that are not in the tables yet. False , and nothing changes , if the last stored rows are not the ones of the candles before them

    def Add(interval,tables,Rows): # Rows : of each table , for that number of candles

        candles,stored,*others = [ dsh.CountRows_SQL(table) for table in [ f"rawData_{interval}_s" ] + tables ]

        if any( count != stored for count in others ) or stored > candles or stored == 0 < candles:
            return False

        if candles == 0:
            return True

        new,known = candles - stored , min(stored,CHECKED)

        for table,rows in zip(tables,Rows(HISTORY + known + new)):

            first = len(rows) - new

            before,again = [ np.array(x,dtype = float) for x in ( dsh.GetDataArray_SQL(table,"*",known) , rows[first-known:first] ) ]   # NULL becomes NaN

            if not np.array_equal(before,again,equal_nan = True):
                return False

            dsh.InsertRows(table,rows[first:])

        return True

    steps = [ ( x , [ f"{table}_{x}_s" for table in PROCESSED_TABLES ] , partial(IndicatorRows,x,KeepAlive) ) for x in INTERVALS ]

    steps.append( ( '1h' , ["nestedVertexComputation_1h_15min_s"] , lambda last: [ NestedVertexRows(KeepAlive,last) ] ) )

    with dsh.dataBase: # all the tables or none

        if all( Add(*step) for step in steps ):
            return True

        dsh.dataBase.rollback()

    return False


def StoredTopology(): # rows of each period , by the start of the day or week

    return { period : { row[0] : row for row in dsh.GetDataArray_SQL_AllCols(f"persistenceDistance_{period}") } for period in tpm.PERIODS }


def ProcessTopology(ShowProgress,known,onlyNew): # known : StoredTopology , these rows are not computed again. onlyNew : they are still in the tables

    InBackground(tpm.LoadPackages,lambda: ShowProgress('1d',"topology"))()

    for period,(interval,candleMs,periodMs) in tpm.PERIODS.items():

        rows = known.get(period,{})

        # the last known period is compared with the next one
        openTimes = OpenTimes(interval,since = max(rows,default = 0) if onlyNew else 0)

        # the indicators that both intervals have
        indicators = dsh.GetDataArray_SQL(f"proc_Ord0_Data_{interval}_s","DHL,DOC,DHO,DLC,DV,DTMR,DP,DTC",len(openTimes))

        newRows = tpm.computePeriodDistances(openTimes,indicators,candleMs,periodMs,
                                             lambda done,total: ShowProgress(interval,f"topology {done} of {total}"),rows)

        dsh.AddData2DArray_SQL(f"persistenceDistance_{period}",newRows)

        dsh.SetPersistenceMeta_SQL(period,datetime.now().strftime("%d-%m-%Y"),len(newRows) + ( len(rows) if onlyNew else 0 ))


def ProcessAllData(onlyNew = False): # onlyNew : adds the new candles to what is stored , if that is right

    print("ProcessAllData --- Start")

    with LongJob() as KeepAlive:

        def ShowProgress(interval,step):

            lb_processedCount[INTERVALS.index(interval)].configure(text = f" Processing : {step} ")

            KeepAlive()

        known = StoredTopology() if onlyNew else {}

        added = onlyNew and AddNewRows(KeepAlive)

        if not added:

            ClearProcessedData(KeepAlive)

            RequireCandles(INTERVALS)

            for interval in INTERVALS:
                ShowProgress(interval,"indicators")
                ProcessInterval(interval,KeepAlive)

            KeepAlive()

            ProcessNestedVertex(KeepAlive)

        KeepAlive()

        ProcessTopology(ShowProgress,known,added)

    print("ProcessAllData --- End") # Process All Data


RANGE_MODELS = { '1d' : ('1h',None) , '1h' : ('1h','DHL_1h_Q') , '15m' : ('15m','DHL_15m_V') }   # candles used and trained model in NN , None : next 24 hours with the simple formula


RANGE_MARGIN = ( 0.55 , 1.9 )   # 8 in 10 real ranges are between these multiples of the predicted one ( 74% to 88% in each year since 2019 )


def RangeText(DHL,running = None,happened = 100): # DHL : None with too few candles , running : low limit , prediction and high limit ( DHL ) of a candle that already started , happened : range ( DHL ) that the candle already has

    if DHL is None:
        return f"needs {max(nnm.rangeWindows)//24} days of candles"

    candleRange = max(DHL,happened) - 100   # high above the low
    low,high = [ candleRange * x for x in RANGE_MARGIN ]
    low = max( low , happened - 100 )

    if running is not None:
        low,candleRange,high = [ x - 100 for x in running ]

    return f"{candleRange:.2f} % (80% : {low:.2f} to {high:.2f})"


PRICE_MARGIN = 1.2   # in 8 of 10 times the price does not go further than this multiple of the predicted range from the last close , up or down ( 77% to 81% in each year since 2019 )
MOVED_WEIGHT = 0.3   # of what a running candle already moved , against the range predicted before it. On BNB and SOL , not used to choose it , 80% to 88% stay inside in each quarter of the candle , 2021 to 2026


def PriceText(candles,DHL,running = None): # between which prices it stays until the end of that time. DHL , running : as in RangeText

    if DHL is None:
        return "---"

    candle = nnm.RunningCandle(candles)
    since = ""

    if running is None:
        last = candle[2] if candle is not None else dsh.GetDataArray_SQL(f"rawData_{candles}_s ORDER BY openTime DESC LIMIT 1","close")[0][0]   # after a large move , the close before the running hour is far away
        expected = max(0,DHL - 100)
    else: # the price moves with the square root of the time , of the one that passed and of the one that is left
        highest,lowest,last,over = candle

        if over >= 1: # the stored candles are old
            return f"{lowest:.0f} to {highest:.0f} (80%)"

        expected = ( (1 - MOVED_WEIGHT) * max(0,DHL - 100) + MOVED_WEIGHT * (running[0] - 100) / over**0.5 ) * (1 - over)**0.5

        since = " from " + nnm.FormatTime(nnm.NextOpenTime(candles) + over * dsh.INTERVAL_MS[candles])[11:16]   # of the last download , minutes later the price can already be out of them. " UTC" does not fit in the window

    limit = 1 + PRICE_MARGIN * expected / 100

    low,high = float(last) / limit , float(last) * limit

    if candle is not None and running is None: # the 24 hours start with the running one. It already left their limits in 0.2% of the hours , the ones with the large moves
        low,high = min(low,candle[1]) , max(high,candle[0])

    return f"{low:.0f} to {high:.0f} (80%){since}"


shownCandles = {}   # open time of the candle of each prediction in the window


def CandleText(interval,openTime):

    start = "From" if interval == '1d' else "Candle"   # 1d : next 24 hours

    if openTime is None:
        return f" {start} : --- "

    closed = datetime.now().timestamp()*1000 >= openTime + dsh.INTERVAL_MS[interval] # the stored candles are old , or the prediction is on the screen for long

    return f" {start} : {nnm.FormatTime(openTime)}{' (closed)' if closed else ''} "


def ShowPrediction(interval,openTime = None,candleRange = "---",prices = "---",priceChange = "---",note = ""): # only 1h has a line for the price change and the note

    shownCandles[interval] = openTime

    texts = [ CandleText(interval,openTime) , f" Range : {candleRange} " , f" Price : {prices} " , f" Price change : {priceChange} " , note ]

    for label,text in zip(lb_prediction[interval],texts):
        label.configure(text = text)


def ShowClosedCandles():

    for interval,openTime in shownCandles.items():
        lb_prediction[interval][0].configure(text = CandleText(interval,openTime))


RETRY_MINUTES = [1,2,4,8,15]   # until UpdateByItself tries again , the last one repeats. Binance blocks for longer who insists

attempts = 0      # of UpdateByItself since the predictions were up to date
nextAttempt = 0   # not before this time , in seconds


def UpdateByItself(): # with the option of the window , when the candle of a prediction is over or there is no prediction

    global attempts,nextAttempt

    now = datetime.now().timestamp()

    over = any( openTime is None or now >= (openTime + dsh.INTERVAL_MS[interval])/1000 + dsh.FINAL_AFTER + 5   # 5 more seconds , the clocks are not equal
                for interval,openTime in shownCandles.items() )

    if not over or not check_KeepUpdated.get():

        if attempts > 0:
            attempts,nextAttempt = 0,0
            lb_updateFailed.configure(text = "")

        return

    if dsh.lockIsMine or now < nextAttempt: # this also runs during a job , to keep the window alive
        return

    nextAttempt = now + 60*RETRY_MINUTES[min(attempts,len(RETRY_MINUTES) - 1)]
    attempts += 1

    try:
        UpdateAndPredict(onlyNew = True)
    except Exception as error: # not in a box , there can be nobody to close it
        traceback.print_exception(error)
        lb_updateFailed.configure(text = f"failed at {datetime.now():%H:%M}, see the terminal")


# in UTC , the dates that the BLS ( bls.gov/schedule ) and the Fed ( federalreserve.gov , revised on 12/11/2026 ) published for 2027. They can still change
NEWS = {
    "US inflation figures" : ["2027-01-13 13:30","2027-02-11 13:30","2027-03-10 13:30","2027-04-13 12:30","2027-05-12 12:30","2027-06-10 12:30",
                              "2027-07-14 12:30","2027-08-11 12:30","2027-09-14 12:30","2027-10-14 12:30","2027-11-10 13:30","2027-12-10 13:30"],
    "US jobs figures" : ["2027-01-08 13:30","2027-02-05 13:30","2027-03-05 13:30","2027-04-02 12:30","2027-05-07 12:30","2027-06-04 12:30",
                         "2027-07-02 12:30","2027-08-06 12:30","2027-09-03 12:30","2027-10-08 12:30","2027-11-05 12:30","2027-12-03 13:30"],
    "Fed decision" : ["2027-01-27 19:00","2027-03-17 18:00","2027-04-28 18:00","2027-06-09 18:00","2027-07-28 18:00","2027-09-15 18:00","2027-11-17 19:00"],
}

newsNames = dict(sorted( (datetime.fromisoformat(time + "+00:00").timestamp(),name) for name,times in NEWS.items() for time in times ))   # by the time in seconds


def NewsText(now): # now : in seconds. The first news of the next 24 hours , until the end of its 1h candle

    for time,name in newsNames.items():
        if now < time - time%3600 + 3600 and time - now <= 24*3600:
            return f" {name} at {datetime.fromtimestamp(time,timezone.utc):%H:%M} UTC : the limits of that candle often fail, its range is usually 1.5 to 4.5 times the predicted one "

    year = datetime.fromtimestamp(now,timezone.utc).year
    if year > datetime.fromtimestamp(max(newsNames),timezone.utc).year: # without this it would look as if there were none
        return f" The dates of the US news of {year} are missing in the program : it can not warn of them "

    return ""


def KeepCandlesCurrent(): # while the window is open

    ShowClosedCandles()

    lb_news.configure(text = NewsText(datetime.now().timestamp()))

    rootUI.after(5000,KeepCandlesCurrent)

    UpdateByItself() # after the line above , it can take some seconds


def CollectGarbage(): # while the window is open. Not automatically , it can happen in another thread and there a closed chart ends the program

    gc.disable()
    gc.collect()

    rootUI.after(60000,CollectGarbage)


def CloseWindow(): # and its timers , the program goes on while a chart is open and there they would write errors in the terminal

    for timer in rootUI.tk.splitlist(rootUI.tk.call("after","info")):
        rootUI.tk.call("after","cancel",timer)

    rootUI.destroy()


def ClearPredictions():

    for interval in RANGE_MODELS:
        ShowPrediction(interval)


def StoredCandles(): # first and last open time of each interval

    return [ dsh.StoredBounds(f"rawData_{interval}_s") for interval in INTERVALS ]


predictedFrom = None   # StoredCandles of the predictions in the window


def ClearOldPredictions(): # all of them if the candles changed. If not , the text of one that did not end

    changed = StoredCandles() != predictedFrom

    for interval in RANGE_MODELS:
        if changed or shownCandles.get(interval) is None:
            ShowPrediction(interval)


def PredictRange(model): # and a note if it is not from that model

    if model is None:
        return nnm.PredictNextDay() , ""

    try:
        return nnm.PredictNextCandle(model)["DHL"] , ""

    except ValueError as error:

        if model != 'DHL_1h_Q':
            raise

        DHL = nnm.PredictNextCandle('DHL_1h_V')["DHL"] # does not need the 15m candles , fails too if the 1h candles are the problem

        print("1h range predicted with DHL_1h_V :",error)

        return DHL , "simpler model used, see the terminal"


def PredictInterval(interval): # the texts of ShowPrediction

    candles,model = RANGE_MODELS[interval]

    DHL,note = PredictRange(model)

    priceChange = "---"
    running = None
    happened = 100

    if interval == '1d' and DHL is not None: # the 24 hours start with the running one. It is above the low limit in 3% of the hours , the ones with the large moves
        started = nnm.PredictRunningCandle(candles,DHL)
        happened = started[0] if started is not None else 100

    if interval == '1h': # DP_1h has more error than "the price does not change"
        try:
            priceChange = f"{nnm.PredictNextCandle('DP_1h')['DP'] - 100:+.2f} % (not reliable)"   # close against the previous close
        except ValueError as error: # the range does not need it
            print("1h price change :",error)

    if interval != '1d':
        running = nnm.PredictRunningCandle(candles,DHL)

    return nnm.NextOpenTime(candles) , RangeText(DHL,running,happened) , PriceText(candles,DHL,running) , priceChange , note


def PredictCandle(): # next candle of 15m and 1h , next 24 hours

    global predictedFrom

    print("PredictCandle --- Start")

    RequireCandles(['1h','15m']) # the ones that RANGE_MODELS uses

    intervals = [ x for x,(candles,_) in RANGE_MODELS.items() if HasCandles(candles) ] # "Add Raw Data" can import a single interval

    predictions = {}
    errors = []

    with LongJob() as KeepAlive:

        ClearPredictions() # not before, another window can be working

        candles = StoredCandles()

        for interval in intervals: # one that fails does not hide the others

            ShowPrediction(interval,candleRange = "predicting...")

            KeepAlive()

            try:
                predictions[interval] = PredictInterval(interval)
            except ValueError as error:
                errors.append(f"{interval} : {error}")

    predictedFrom = candles

    for interval,texts in predictions.items(): # the end of a long job clears them
        ShowPrediction(interval,*texts)

    if len(errors) > 0:
        raise ValueError("\n".join(errors))

    print("PredictCandle --- End") # Predict Candle


def UpdateAndPredict(onlyNew = False): # the last closed candles of every interval , their processing and the predictions. onlyNew : nobody asked for older candles

    with dsh.OnlyThisProgram(): # another window does not start between the steps

        days = 1 if onlyNew and all(first is not None for first,_ in StoredCandles()) else None  # from the last stored candle on , even if it is older than that

        RunImport(dsh.UpdateRawData, INTERVALS, days)

        ProcessAllData(onlyNew = True)

        PredictCandle()


def ShowPastPredictions(): # the ones that the program would have made before each candle , against what happened

    print("ShowPastPredictions --- Start")

    RequireCandles(['1h','15m'])

    past = {}

    with LongJob() as KeepAlive:

        for interval,title in [('15m',"next 15m candle"),('1h',"next 1h candle"),('1d',"next 24 hours")]:

            KeepAlive()

            candles,model = RANGE_MODELS[interval]

            if HasCandles(candles):
                past[title] = nnm.PastRanges(model)[-1000:]

                if len(past[title]) == 0 and model == 'DHL_1h_Q': # too few 15m candles , the current prediction uses the other model too
                    past[title + ", simpler model"] = nnm.PastRanges('DHL_1h_V')[-1000:]

        InBackground(import_module,KeepAlive)("matplotlib.pyplot")   # the first time in a computer it looks at all the fonts

    past = { title : rows for title,rows in past.items() if len(rows) > 0 }

    if len(past) == 0:
        raise ValueError("not enough candles, import more days")

    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(nrows=len(past), squeeze=False, figsize=(10,6), layout="constrained")   # fits in a laptop

    fig.suptitle("Past predictions, each one made before its candle began\n\n")   # the names of the colours are below it

    for ax,(title,rows) in zip(axs[:,0],past.items()):

        times = rows[:,0].astype('int64').astype('datetime64[ms]')
        predicted,real,moved = rows[:,1:].T - 100
        low,high = [ predicted * x for x in RANGE_MARGIN ]
        inside = ( low <= real ) & ( real <= high )
        pricesInside = moved <= predicted * PRICE_MARGIN

        ax.set_title(f"{title} : of the last {len(rows)}, {inside.mean()*100:.0f} % of the ranges and {pricesInside.mean()*100:.0f} % of the prices stayed between their limits")

        times,predicted,real,low,high,inside = [ x[-168:] for x in (times,predicted,real,low,high,inside) ]   # a week of hours , more points can not be told apart

        ax.fill_between(times, low, high, color = "#257de0", alpha = 0.15, linewidth = 0, label = "limits (80%)")
        ax.plot(times, predicted, color = "#257de0", linewidth = 2, label = "predicted")
        ax.scatter(times[inside], real[inside], s = 12, color = "#666666", zorder = 3, label = "real")
        ax.scatter(times[~inside], real[~inside], s = 26, color = "#f47230", marker = "^", zorder = 3, label = "real, outside the limits")

        ax.set_ylabel("range in %")
        ax.set_ylim(bottom = 0)
        ax.margins(x = 0.01)
        ax.grid(color = "#e7e7e7")
        ax.set_axisbelow(True)

    axs[-1,0].set_xlabel("time in UTC")

    fig.legend(*axs[0,0].get_legend_handles_labels(), loc = "upper center", bbox_to_anchor = (0.5,0.97), ncols = 4, frameon = False)

    plt.show()

    print("ShowPastPredictions --- End") # Show Past Predictions


def PrintSizes(tableName): # tableName : without the interval

    for interval in SelectedIntervals():

        data = dsh.GetDataArray_SQL_AllCols(f"{tableName}_{interval}_s")

        if len(data) == 0:
            print(f"{interval} :  No Data")
        else:
            print(f"{interval} :  Data rows : {len(data)} ||  data cols : {len(data[0])}")


def PrintProcData():

    PrintSizes("proc_Ord0_Data") # Print Proc Data


def PrintRawData():

    PrintSizes("rawData") # Print Raw Data


def PrintMetaData():

    for interval in SelectedIntervals():

        first,last = dsh.StoredBounds(f"rawData_{interval}_s")

        if first is None:
            print(f"{interval} : no candles")
            continue

        summary = dsh.GetRawDataSummary(interval, True)

        print(f"{interval} : {summary['rawCount']} candles, from {nnm.FormatTime(first)} to {nnm.FormatTime(last)}, updated {summary['lastUpdate'] or '---'}") # Print Meta Data


def UpdateUI():
    
    for x, interval in enumerate(INTERVALS):

        summary = dsh.GetRawDataSummary(interval, True)

        lb_lastUpdate[x].configure(text = f" Last Data Update : {summary['lastUpdate'] or '---'} ")
        lb_rawCount[x].configure(text = f" Raw Data : {summary['rawCount']} candles ({summary['rawDays']:.1f} days) ")
        lb_processedCount[x].configure(text = f" Processed Data : {summary['processedCount']} candles ({summary['processedDays']:.1f} days) ")

    ClearOldPredictions() # Update UI

#dsh.ExcelDataDebug(dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_1d"))

def ShowPanels(fig,axs,title,panelTitles): # one title per panel , all of them by 1h candle

    fig.suptitle(title)

    for ax,panelTitle in zip(axs,panelTitles):
        ax.set_title(panelTitle)

    axs[-1].set_xlabel("1h candle, oldest first")

    import matplotlib.pyplot as plt

    plt.show()


def DebugFunc_1():

    for interval in ['1h','15m']: # it compares both
        RequireCandles([interval])

    # the values stored by the last Process Data, already matched by candle time
    stored = dsh.GetDataArray_SQL_AllCols("nestedVertexComputation_1h_15min_s")

    if len(stored) == 0:
        raise ValueError("there are no processed 1h candles, press 'Clear and Process Raw Data'")

    retVal_1,retVal_2,deltaArray = np.array(stored,dtype = float).reshape(-1,3).T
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
    
    import matplotlib.pyplot as plt   # here, the window opens earlier without it

    fig, axs = plt.subplots(nrows=2, ncols=1, layout="constrained")

    axs[0].scatter( datalen, np.array(retVal_1) , s = 5 )
    axs[1].scatter( datalen, np.array(retVal_2) , s = 5 )

    ShowPanels(fig,axs,"Each hour against its four 15m candles",["distance from the 1h candle to its 15m candles","distance between the 15m candles"])


def DebugFunc_2():

       print(" === DebugFunc_2 ")

       #output  = dpm.tradeCountAnomalyDetector( dsh.GetDataArray_SQL_AllCols("rawData_1d_s") )

       #datalen = np.arange(len(output))

       #plt.plot( datalen,np.array(output), c = 'red' )  

       #plt.show()

       print(" === ZeroOrderIndicators_1h ")

       RequireCandles(['1h'])

       # everything comes from the same candles, the processed tables can be older than the raw data
       rawData = dsh.GetDataArray_SQL_AllCols("rawData_1h_s")

       zeroOrder = dpm.ZeroOrderIndicators_1h(rawData)

       print(" === FirstOrderIndicators ")

       avgVolPerTrade,priceChangePerTrade,*ignore = dpm.FirstOrderIndicators(rawData,*zeroOrder[:5])

       print(" === operatorAnalysis ")

       output_1,output_2,output_3 = dpm.operatorAnalysis( list(zip(*zeroOrder)) , avgVolPerTrade , priceChangePerTrade , '1h' )
     
       #print(" ---------------------------------------- ")
       
       #print(output_1)
       #print(" ---------------------------------------- ")
       
       #print(output_2)
       #print(" ---------------------------------------- ")

       #print(output_3)
       #print(" ---------------------------------------- ")

       pastPriceDelta   = dpm.InterUnitPriceDelta_01(rawData)
       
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

    RequireCandles(['1h'])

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

    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(nrows=4, ncols=1, layout="constrained")

    axs[0].plot( datalen, np.array(secondOrderDelta_Close) )
    axs[1].plot( datalen, np.array(secondOrderDelta_Volume) )
    axs[2].plot( datalen, np.array(secondOrderDelta_MakerVolume) )
    axs[3].plot( datalen, np.array(secondOrderDelta_TradeCount)  )

    ShowPanels(fig,axs,"Second order change of the 1h candles",["close","volume","taker buy volume","trade count"])



if __name__ == "__main__":

    rootUI, lb_lastUpdate, lb_rawCount, lb_processedCount, dropdown_TimeInterval , dropdown_Amount , check_KeepUpdated , lb_updateFailed , lb_news , lb_prediction = uih.createUI(ImportAllData,ProcessAllData,AddData,PrintMetaData,PrintProcData,PrintRawData,DebugFunc_1,DebugFunc_2,DebugFunc_3,PredictCandle,UpdateAndPredict,ShowPastPredictions)

    rootUI.protocol("WM_DELETE_WINDOW", CloseWindow)

    UpdateUI()

    KeepCandlesCurrent()

    CollectGarbage()

    rootUI.after(500,LoadPackagesEarly) # the window is drawn first

    print("-- running UI main Loop --")
    rootUI.mainloop()
