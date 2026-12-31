
import requests as req


from datetime import datetime

import sqlite3 as sql

import json

import os 

import ssl

import sys

import time

from contextlib import contextmanager


# the programs use the database, the models and the charts of their own folder, wherever they are started from
# the tests and other scripts that import this module keep the current folder, so they do not reach the real database

def UseProgramFolder():

    programFolder = os.path.dirname(os.path.abspath(__file__))
    script = getattr(sys.modules['__main__'], '__file__', None)  # None in "python -c" and in the console

    if script and os.path.dirname(os.path.abspath(script)) == programFolder:
        os.chdir(programFolder)


UseProgramFolder()

baseAdress = os.getcwd()

def ReadOnlyFolder(): # as in Program Files. Not to Documents, in many computers OneDrive sends it to the internet

    return ValueError(f"the program can not write in its folder, move it to another one, such as {os.path.expanduser('~')}. It is now in {baseAdress}")


@contextmanager
def ExplainDatabase(): # the errors of SQLite do not say what to do. Also for a whole function, as a decorator

    try:
        yield
    except sql.DatabaseError as error:

        code = getattr(error, 'sqlite_errorcode', 0) & 255  # the other bits are details

        if code in (sql.SQLITE_CANTOPEN, sql.SQLITE_READONLY):
            raise ReadOnlyFolder() from error

        if code in (sql.SQLITE_CORRUPT, sql.SQLITE_NOTADB):
            raise ValueError(f"{baseAdress}/SQLite/market.db is damaged ({error}), close the program, move it to another folder and import the candles again") from error

        raise


try:
    os.makedirs(baseAdress + '/SQLite', exist_ok=True)  # the database is not in git
except PermissionError as error:
    raise ReadOnlyFolder() from error

with ExplainDatabase():
    dataBase = sql.connect(baseAdress + '/SQLite/market.db')

cursor = dataBase.cursor()

xlFileAdr = os.getcwd() + "/ExcelData/excelDataMain.xlsx" 

# openTime (ms, UTC) is the primary key: candles are unique and always read in time order
RAW_COLUMNS = "open,high,low,close,volume,tradeCount,takerVolume,openTime INTEGER PRIMARY KEY"

## SQLite -------------------------------------- WPI

# periodStart / periodEnd : UTC ms, the row can only be used from periodEnd onwards
PERSISTENCE_COLUMNS = ("periodStart,periodEnd,"
    "aproxBottleneckDistance_H0,wassersteinDistance_1_H0,wassersteinDistance_2_H0,"
    "aproxBottleneckDistance_H1,wassersteinDistance_1_H1,wassersteinDistance_2_H1")

def HasPeriodStart(cursor_,table): # also False if there is no such table

    return "periodStart" in [ x[1] for x in cursor_.execute(f"PRAGMA table_info({table})").fetchall() ]


# databases created before the topology was connected have these tables without times and with one homology dimension

def UpgradePersistenceTables(cursor_):

    for period in ('1d','1w'):

        table = f"persistenceDistance_{period}"

        if not HasPeriodStart(cursor_,table):
            # nothing ever wrote to the old table
            cursor_.execute(f"DROP TABLE {table}")
            cursor_.execute(f"CREATE TABLE {table}({PERSISTENCE_COLUMNS})")  # UpgradePersistenceTables


def startupSQLiteDataSources():

    dataBase = sql.connect(baseAdress + '/SQLite/market.db')

    cursor_ = dataBase.cursor()

    if all( HasPeriodStart(cursor_,f"persistenceDistance_{period}") for period in ('1d','1w') ):   # the last tables to be created
        print("SQL main tables already exist")   # only read until here, so another program can be using the database
        dataBase.close()
        return

    cursor_.execute("BEGIN IMMEDIATE")   # all the tables or none, if the program closes half-way. A second program waits for the first

    # old versions could be closed before the last table: what they left has no rows, so it is only completed
    if cursor_.execute("SELECT name FROM sqlite_master WHERE name='persistenceDistance_1w'").fetchone() is None:


         # SPOT
         cursor_.execute(f"CREATE TABLE IF NOT EXISTS rawData_1d_s({RAW_COLUMNS})")

         cursor_.execute("CREATE TABLE IF NOT EXISTS rawData_1d_meta_s(lastUpdateDate,lastEndTime,rawDataCount,processedDataCount)")


         cursor_.execute("CREATE TABLE IF NOT EXISTS proc_Ord0_Data_1d_s(DHL,DOC,DHO,DLC,DV,DVM7,DVM25,DVM50,DVM100,DVM200,DTMR,DTMRMA7,DTMRMA14,DTMRMA21,DP,DTC)")
         
         cursor_.execute("CREATE TABLE IF NOT EXISTS proc_Ord1_Data_1d_s(AVPT,PCPT,DHOLC,DHLOC,DPAT7MA30MA,DAAT7MA30MA,EDP)")

         cursor_.execute("CREATE TABLE IF NOT EXISTS secondOrderDelta_1d_s(close_SOD,volume_SOD,tradeCount_SOD,makerVolume_SOD)")

         cursor_.execute("CREATE TABLE IF NOT EXISTS operatorAnalysis_1d_s(OpA_1,OpA_2,OpA_3)")
         

         
         cursor_.execute(f"CREATE TABLE IF NOT EXISTS rawData_1h_s({RAW_COLUMNS})")

         cursor_.execute("CREATE TABLE IF NOT EXISTS rawData_1h_meta_s(lastUpdateDate,lastEndTime,rawDataCount,processedDataCount)")


         cursor_.execute("CREATE TABLE IF NOT EXISTS proc_Ord0_Data_1h_s(DHL,DOC,DHO,DLC,DV,DVM8,DTMR,DTMRMA8,DP,DTC)")

         cursor_.execute("CREATE TABLE IF NOT EXISTS proc_Ord1_Data_1h_s(AVPT,PCPT,DHOLC,DHLOC,DPAT7MA30MA,DAAT7MA30MA,EDP)")

         cursor_.execute("CREATE TABLE IF NOT EXISTS secondOrderDelta_1h_s(close_SOD,volume_SOD,tradeCount_SOD,makerVolume_SOD)")

         cursor_.execute("CREATE TABLE IF NOT EXISTS operatorAnalysis_1h_s(OpA_1,OpA_2,OpA_3)")
         
         cursor_.execute("CREATE TABLE IF NOT EXISTS nestedVertexComputation_1h_15min_s(VTM,VTV,VTM_VTV_Delta)")



         cursor_.execute(f"CREATE TABLE IF NOT EXISTS rawData_15m_s({RAW_COLUMNS})")

         cursor_.execute("CREATE TABLE IF NOT EXISTS rawData_15m_meta_s(lastUpdateDate,lastEndTime,rawDataCount,processedDataCount)")
      
         
         cursor_.execute("CREATE TABLE IF NOT EXISTS proc_Ord0_Data_15m_s(DHL,DOC,DHO,DLC,DV,DTMR,DP,DTC)")

         cursor_.execute("CREATE TABLE IF NOT EXISTS proc_Ord1_Data_15m_s(AVPT,PCPT,DHOLC,DHLOC,DPAT7MA30MA,DAAT7MA30MA,EDP)")

         cursor_.execute("CREATE TABLE IF NOT EXISTS secondOrderDelta_15m_s(close_SOD,volume_SOD,tradeCount_SOD,makerVolume_SOD)")

         cursor_.execute("CREATE TABLE IF NOT EXISTS operatorAnalysis_15m_s(OpA_1,OpA_2,OpA_3)")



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
         cursor_.execute(f"CREATE TABLE IF NOT EXISTS rawData_1d_f({RAW_COLUMNS})")

         cursor_.execute("CREATE TABLE IF NOT EXISTS rawData_1d_meta_f(lastUpdateDate,lastEndTime,rawDataCount,processedDataCount)")

         cursor_.execute("CREATE TABLE IF NOT EXISTS proc_Ord0_Data_1d_f(DHL,DOC,DHO,DLC,DV,DVM7,DVM25,DVM50,DVM100,DVM200,DTMR,DTMRMA7,DTMRMA14,DTMRMA21)")


         cursor_.execute(f"CREATE TABLE IF NOT EXISTS rawData_1h_f({RAW_COLUMNS})")

         cursor_.execute("CREATE TABLE IF NOT EXISTS rawData_1h_meta_f(lastUpdateDate,lastEndTime,rawDataCount,processedDataCount)")

         cursor_.execute("CREATE TABLE IF NOT EXISTS proc_Ord0_Data_1h_f(DHL,DOC,DHO,DLC,DV,DVM8,DTMR,DTMRMA8)")


         cursor_.execute(f"CREATE TABLE IF NOT EXISTS rawData_15m_f({RAW_COLUMNS})")

         cursor_.execute("CREATE TABLE IF NOT EXISTS rawData_15m_meta_f(lastUpdateDate,lastEndTime,rawDataCount,processedDataCount)")

         cursor_.execute("CREATE TABLE IF NOT EXISTS proc_Ord0_Data_15m_f(DHL,DOC,DHO,DLC,DV,DTMR)")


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


         cursor_.execute("CREATE TABLE IF NOT EXISTS meta_PDD_1d(lastUpdateDate,dataCount)")

         cursor_.execute(f"CREATE TABLE IF NOT EXISTS persistenceDistance_1d({PERSISTENCE_COLUMNS})")

         cursor_.execute("CREATE TABLE IF NOT EXISTS meta_PDD_1w(lastUpdateDate,dataCount)")

         cursor_.execute(f"CREATE TABLE IF NOT EXISTS persistenceDistance_1w({PERSISTENCE_COLUMNS})")

         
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
         UpgradePersistenceTables(cursor_)

         dataBase.commit()

         print("SQL main tables already exist")

    dataBase.close()  # startupSQLiteDataSources




# two windows that process at the same time would store the indicators twice
# the lock is on a file of its own, so the readers of the data base do not wait. It ends with the program, even if it is killed

lockIsMine = False

@contextmanager
def OnlyThisProgram(): # can be used again inside itself

    global lockIsMine

    if lockIsMine:
        yield
        return

    with ExplainDatabase():

        lock = sql.connect(baseAdress + '/SQLite/market.db-busy', timeout=0, isolation_level=None)

        try:

            try:
                lock.execute("BEGIN EXCLUSIVE")
            except sql.OperationalError as error:
                if "locked" not in str(error):
                    raise
                raise ValueError("another window of the program is working, wait until it ends and try again") from error

            lockIsMine = True
            yield

        finally:
            lockIsMine = False
            lock.close()  # OnlyThisProgram


## BINANCE API -------------------------------------- WPI

DAY_MS = 24*60*60*1000

INTERVAL_MS = { '1d' : DAY_MS , '1h' : 60*60*1000 , '15m' : 15*60*1000 }

SPOT_URL    = 'https://api.binance.com/api/v3'
FUTURES_URL = 'https://fapi.binance.com/fapi/v1'

PAGE_LIMIT = 1000

binanceSession = req.Session()  # keeps the connection open, a long import needs over 100 requests


# requests only trusts its own list of certificates. An antivirus, or the network of a company, that opens the secure connections
# adds one to Windows, where the browsers and pip find it

class WindowsCertificates(req.adapters.HTTPAdapter): # that list and these

    def init_poolmanager(self, *args, **options):

        try:
            self.context = ssl.create_default_context()
        except ssl.SSLError:  # one of Windows is damaged, older versions of Python read none then
            self.context = ssl.create_default_context(cafile=req.certs.where())

        self.context.verify_flags &= ~ssl.VERIFY_X509_STRICT  # since Python 3.13 it refuses the incomplete ones, that many of these are

        super().init_poolmanager(*args, ssl_context=self.context, **options)

    def proxy_manager_for(self, proxy, **options):

        return super().proxy_manager_for(proxy, ssl_context=self.context, **options)


binanceSession.mount('https://', WindowsCertificates())


def RawTableName(time_interval, spot_true_futures_false):

    return f"rawData_{time_interval}_{'s' if spot_true_futures_false else 'f'}"


def MetaTableName(time_interval, spot_true_futures_false):

    return f"rawData_{time_interval}_meta_{'s' if spot_true_futures_false else 'f'}"


REFUSALS = {  # by status, trying again does not help
    403 : "Binance refused the connection (403), a firewall or a VPN can be the cause" ,
    418 : "Binance blocked this internet address for some time, after too many requests (418). Try again later" ,
    451 : "Binance does not answer to this country or network (451)"
}

class Refused(req.HTTPError): # the message is one of the sentences above

    pass


def GetBinance(path, params, spot_true_futures_false): # single place where the source is chosen

    baseUrl = SPOT_URL if spot_true_futures_false else FUTURES_URL

    response = binanceSession.get(baseUrl + path, params=params, timeout=30)

    if response.status_code in REFUSALS:
        raise Refused(REFUSALS[response.status_code], response=response)

    response.raise_for_status()

    return response.json()


RETRY_WAITS = [1,2,4,8]  # seconds before each new attempt

# the last two : a damaged answer, and a web page instead of the data (a proxy, a hotel network)
PASSING_FAILURES = ( req.HTTPError, req.ConnectionError, req.Timeout, req.exceptions.ChunkedEncodingError,
                     req.exceptions.ContentDecodingError, req.exceptions.JSONDecodeError )

LONGEST_WAIT = 120       # seconds, if Binance asks for more the download fails


def SecondsToWait(error, wait): # wait : planned for this attempt. None if trying again is no use

    if error.response is None:  # no answer, or it was cut
        return wait

    status = error.response.status_code

    if status == 429:  # too many requests. 418 is a ban, that new requests make longer
        asked = error.response.headers.get('Retry-After', '')
        wait = max( wait , int(asked) if asked.isdigit() else 0 )  # Binance sends seconds, HTTP also allows a date
        return wait if wait <= LONGEST_WAIT else None

    return wait if status >= 500 else None


def Wait(seconds, onWait): # onWait is called every second

    for _ in range(seconds):
        time.sleep(1)
        onWait()


# tries again after a passing failure, onWait is called every second meanwhile
# needsNetwork : without any answer it fails at once, the user does not wait to know that there is no network

def GetBinancePatiently(path, params, spot_true_futures_false, onWait, needsNetwork=False):

    for plannedWait in RETRY_WAITS:

        try:
            return GetBinance(path, params, spot_true_futures_false)

        except PASSING_FAILURES as error:

            wait = SecondsToWait(error, plannedWait)

            if wait is None or ( needsNetwork and error.response is None ):
                raise

            print(f"{error} , trying again in {wait} s")

        Wait(wait, onWait)

    return GetBinance(path, params, spot_true_futures_false)  # GetBinancePatiently


def onPage(time_interval, count): # called after each downloaded page and every second of a wait, the window replaces it to show the progress

    pass


def FetchCandles(time_interval, startTime, endTime, spot_true_futures_false, symbol='BTCUSDT'): # candles with startTime <= openTime <= endTime, oldest first

    rows = []

    while startTime <= endTime:

        page = GetBinancePatiently('/klines', {
            'symbol': symbol,
            'interval': time_interval,
            'startTime': startTime,
            'endTime': endTime,
            'limit': PAGE_LIMIT
        }, spot_true_futures_false, lambda: onPage(time_interval, len(rows)))

        # ( open , high , low , close , volume , trade count , taker volume , open time )
        rows += [ [ k[1], k[2], k[3], k[4], k[5], k[8], k[9], k[0] ] for k in page ]

        onPage(time_interval, len(rows))

        if len(page) < PAGE_LIMIT:
            break

        startTime = page[-1][0] + 1  # both bounds are inclusive

    print(f"{symbol} {time_interval} : {len(rows)} candles downloaded")

    return rows


def HasOpenTime(tableName): # False for old tables: openTime missing, or added later without being the key

    return any( col[1] == 'openTime' and col[5] == 1 for col in dataBase.execute(f"PRAGMA table_info({tableName})") )


@ExplainDatabase()
def StoredBounds(tableName): # first and last openTime, None if there are no candles with time

    if not HasOpenTime(tableName):
        return None, None

    return dataBase.execute(f"SELECT MIN(openTime), MAX(openTime) FROM {tableName}").fetchone()


# the readers only compare the number of rows, so the indicators of other candles would be taken as the ones of the new candles
# and the topology of a past day is not computed again, only its first time

def DeleteIndicators(time_interval, spot_true_futures_false): # inside the transaction that replaces the candles

    if not spot_true_futures_false:  # the futures are not processed
        return

    tables = [ f"{x}_{time_interval}_s" for x in ("proc_Ord0_Data","proc_Ord1_Data","secondOrderDelta","operatorAnalysis") ]

    if time_interval in ('1h','15m'):
        tables += [ "nestedVertexComputation_1h_15min_s" , { '15m' : "persistenceDistance_1d" , '1h' : "persistenceDistance_1w" }[time_interval] ]

    for table in tables:
        dataBase.execute(f"DELETE FROM {table}")  # DeleteIndicators


# all intervals are written in one transaction, or none
# expectedBounds : StoredBounds of each interval when the download was planned
# returns False, and writes nothing, if another program changed them since then

@ExplainDatabase()
def StoreRawData(rowsByInterval, spot_true_futures_false, replace, now=None, expectedBounds={}):

    if now is None:
        now = datetime.now().timestamp()*1000

    updateDate = datetime.fromtimestamp(now/1000).strftime("%d-%m-%Y %H:%M")

    with dataBase: # commits, or rolls back on error

        dataBase.execute("BEGIN IMMEDIATE")  # waits for a program that is writing, a plain BEGIN fails at the first write

        for time_interval, bounds in expectedBounds.items():
            if StoredBounds(RawTableName(time_interval, spot_true_futures_false)) != bounds:
                return False

        for time_interval, rows in rowsByInterval.items():

            table = RawTableName(time_interval, spot_true_futures_false)

            if not HasOpenTime(table):  # old rows have no time, they can not be merged
                dataBase.execute(f"DROP TABLE {table}")
                dataBase.execute(f"CREATE TABLE {table}({RAW_COLUMNS})")
                DeleteIndicators(time_interval, spot_true_futures_false)

            elif replace:
                dataBase.execute(f"DELETE FROM {table}")
                DeleteIndicators(time_interval, spot_true_futures_false)

            InsertRows(table, rows)

            count, lastOpenTime = dataBase.execute(f"SELECT COUNT(*), MAX(openTime) FROM {table}").fetchone()

            if count == 0:
                raise RuntimeError(f"Binance returned no {time_interval} candles")

            dataBase.execute(f"UPDATE {MetaTableName(time_interval, spot_true_futures_false)} SET lastUpdateDate = ?, lastEndTime = ?, rawDataCount = ?",
                             (updateDate, lastOpenTime + INTERVAL_MS[time_interval] - 1, count))

    return True  # StoreRawData


FINAL_AFTER = 5  # seconds from the end of a candle, before that Binance can still add trades to it


def GetImportWindow(days, spot_true_futures_false, onWait): # server time, so a wrong local clock can not let an open candle in

    binanceSession.close()  # the connection of an import some hours ago can be dead without the program knowing. A new one opens by itself

    now = GetBinancePatiently('/time', None, spot_true_futures_false, onWait, needsNetwork=True)['serverTime']

    # a stored candle is never downloaded again, so the last one has to be final. The longer candles end together with a 15m one
    Wait(FINAL_AFTER - now % INTERVAL_MS['15m'] // 1000, onWait)

    # Start at 00:00 UTC so that every interval begins at the same instant
    return max( 0 , now//DAY_MS - days )*DAY_MS , now  # Binance refuses a time before 1970


def ImportRawData(days, time_intervals, spot_true_futures_false): # replaces the stored candles, only after every download succeeded

    startTime, now = GetImportWindow(days, spot_true_futures_false, lambda: onPage(time_intervals[0], 0))

    rowsByInterval = {}

    for time_interval in time_intervals:

        # A candle is closed when openTime + interval <= now
        rowsByInterval[time_interval] = FetchCandles(time_interval, startTime, now - INTERVAL_MS[time_interval], spot_true_futures_false)

    StoreRawData(rowsByInterval, spot_true_futures_false, True, now)  # ImportRawData


def UpdateRawData(days, time_intervals, spot_true_futures_false): # adds the candles missing before and after the stored ones

    startTime, now = GetImportWindow(days, spot_true_futures_false, lambda: onPage(time_intervals[0], 0))

    rowsByInterval = {}
    bounds = { x : StoredBounds(RawTableName(x, spot_true_futures_false)) for x in time_intervals }

    for time_interval in time_intervals:

        endTime = now - INTERVAL_MS[time_interval]
        first, last = bounds[time_interval]

        if first is None:
            rows = FetchCandles(time_interval, startTime, endTime, spot_true_futures_false)
        else:
            rows  = FetchCandles(time_interval, startTime, first - 1, spot_true_futures_false)
            rows += FetchCandles(time_interval, last + 1, endTime, spot_true_futures_false)

        rowsByInterval[time_interval] = rows

    if not StoreRawData(rowsByInterval, spot_true_futures_false, False, now, bounds):
        print("Another program changed the candles during the download, starting again")
        UpdateRawData(days, time_intervals, spot_true_futures_false)  # UpdateRawData


runningCandle = None  # ( open time , highest , lowest and last price , ms from its start ) of the 15m candle that had not ended in the last download. Never stored, a stored candle has to be final


def ReadRunningCandle(): # after a download. The predictions also work without it, so it tries only once

    global runningCandle

    runningCandle = None

    try:
        openTime, _, high, low, close = GetBinance('/klines', {'symbol': 'BTCUSDT', 'interval': '15m', 'limit': 1}, True)[0][:5]
        passed = GetBinance('/time', None, True)['serverTime'] - openTime
        candle = ( openTime, float(high), float(low), float(close), min(passed, INTERVAL_MS['15m']) )
    except ( req.RequestException, LookupError, TypeError, ValueError ) as error:
        print("Predictions without the running 15m candle :", error)
        return

    if passed >= 60_000:  # before that it says nothing yet, and the limits of a whole candle are better
        runningCandle = candle  # ReadRunningCandle


@ExplainDatabase()
def GetRawDataSummary(time_interval, spot_true_futures_false):

    suffix = 's' if spot_true_futures_false else 'f'
    candlesPerDay = DAY_MS // INTERVAL_MS[time_interval]

    lastUpdate, lastEndTime = dataBase.execute(f"SELECT lastUpdateDate, lastEndTime FROM {MetaTableName(time_interval, spot_true_futures_false)}").fetchone()
    rawCount = dataBase.execute(f"SELECT COUNT(*) FROM {RawTableName(time_interval, spot_true_futures_false)}").fetchone()[0]
    processedCount = dataBase.execute(f"SELECT COUNT(*) FROM proc_Ord0_Data_{time_interval}_{suffix}").fetchone()[0]

    return {
        'lastUpdate'     : lastUpdate if lastEndTime else None,  # new databases start with a placeholder date
        'rawCount'       : rawCount,
        'rawDays'        : rawCount/candlesPerDay,
        'processedCount' : processedCount,
        'processedDays'  : processedCount/candlesPerDay
    }  # GetRawDataSummary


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

ROWS_AT_ONCE = 2000   # a table with years of candles takes seconds, the window answers between these parts


def onRows(): # called between the parts of a table that is read or stored, the window replaces it to answer. An exception there stops the rest

    pass


@ExplainDatabase()
def InsertRows(tableName,rows): # in the transaction of the caller

    for first in range(0, len(rows), ROWS_AT_ONCE):

        if first > 0:
            onRows()

        part = rows[first:first+ROWS_AT_ONCE]

        dataBase.executemany(f"INSERT INTO {tableName} VALUES ({','.join('?' * len(part[0]))})", part)  # InsertRows


@ExplainDatabase()
def ReadRows(query):

    reader = dataBase.execute(query)  # its own cursor, what runs between the parts may read too

    rows = []

    while part := reader.fetchmany(ROWS_AT_ONCE):

        if len(rows) > 0:
            onRows()

        rows += part

    return rows  # ReadRows


def AddData2DArray_SQL(libraryName,data):

        print (" AddData --- start ")

        with dataBase:  # commits, or rolls back on error
            InsertRows(libraryName, data)
        
        print (" AddData --- end")  # AddData2DArray_SQL


def GetDataArray_SQL(libraryName,cols_str,last=None): # cols_str format : " col_1 , col_2 , col_3 " , last : number of rows, the last ones, None for all

    print (" GetData --- start")

    query = f"SELECT {cols_str} FROM {libraryName}"

    if last is not None:
        query += f" ORDER BY rowid DESC LIMIT {last}"

    try:
        res = ReadRows(query)
    except sql.OperationalError as error:
        table = libraryName.split()[0]  # without a condition
        if not table.startswith('rawData_') or 'openTime' not in query or HasOpenTime(table):
            raise
        interval = table.split('_')[1]
        raise ValueError(f'the {interval} candles are from an older version of the program, press "Update and Predict" to download them again') from error

    print (" GetData --- end")

    return res if last is None else res[::-1]  # GetDataArray_SQL


def CountRows_SQL(libraryName):

    return GetDataArray_SQL(libraryName,"COUNT(*)")[0][0]


def GetDataArray_SQL_AllCols(libraryName): 

    #print (" GetData --- start")

    res = ReadRows(f"SELECT * FROM {libraryName}")

    print (" Get Data --- " + str(libraryName) + " --- len : " + str(len(res)) )

    #print (" GetData --- end")

    return res  # GetDataArray_SQL_AllCols


@ExplainDatabase()
def SetPersistenceMeta_SQL(period,lastUpdateDate,dataCount):

    with dataBase:
        cursor.execute(f"UPDATE meta_PDD_{period} SET lastUpdateDate = ?, dataCount = ?",(lastUpdateDate,dataCount))  # SetPersistenceMeta_SQL


@ExplainDatabase()
def DeleteLibrary_SQL(libraryName):

    print (" DelData --- start")

    sql = f"DELETE FROM {libraryName}"

    with dataBase:
        cursor.execute(sql)

    print (" DelData --- end")  # DeleteLibrary_SQL

## Excel API ---------------------------------------- WPI

def LoadWorkbook():

    import openpyxl   # here, the window opens earlier without it

    return openpyxl.load_workbook(xlFileAdr)

def GetExcelDataCell(sheetName,row,col):
    wb = LoadWorkbook() 
    sheet = wb[sheetName]

    wb.close()  # GetExcelDataCell

def GetExcelDataRow(sheetName,row,col_Start):
    wb = LoadWorkbook() 
    sheet = wb[sheetName]

    wb.close()  # GetExcelDataRow

def GetExcelDataCol(sheetName,row_Start):
    wb = LoadWorkbook() 
    sheet = wb[sheetName]

    wb.close()  # GetExcelDataCol

def GetExcelDataTable(sheetName,row_Start,col_Start):
    wb = LoadWorkbook() 
    sheet = wb[sheetName]

    wb.close()  # GetExcelDataTable

def WriteExcelDataCell(sheetName,row,col,data):
    wb = LoadWorkbook() 
    sheet = wb[sheetName]

    wb.close()  # WriteExcelDataCell

def WriteExcelRow(sheetName,row,col_Start,data):
    wb = LoadWorkbook() 
    sheet = wb[sheetName]

    wb.close()  # WriteExcelRow

def WriteExcelCol(sheetName,row_Start,col,data):
    wb = LoadWorkbook() 
    sheet = wb[sheetName]

    wb.close()  # WriteExcelCol

def WriteExcelTable(sheetName,row_Start,col_Start,data):
     
    wb = LoadWorkbook() 
    sheet = wb[sheetName]

    wb.close()  # WriteExcelTable
 


def ClearExcelSheet(sheetName):
    
    wb = LoadWorkbook() 
    sheet = wb[sheetName]

    sheet.delete_rows(1,int(sheet.max_row))
    wb.save(xlFileAdr)
    wb.close()  # ClearExcelSheet

def ExcelDataDebug(array):

    ClearExcelSheet("data_Debug")

    print(" --- ExcelDataDebug --- ")

    wb = LoadWorkbook() 
    sheet = wb["data_Debug"]

    count = 0

    for row in array:
        print(row)
        if(count != 0):
            sheet.append(row)
        count += 1

    wb.save(xlFileAdr)
    wb.close()  # ExcelDataDebug


with ExplainDatabase():
    startupSQLiteDataSources()


print(" > initialize Data Source Handler ")


