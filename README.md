the state transition hypothesis excel contains data that has a wrong assumption about the ideal way betti numbers should be used, 
wasserstein distance is never computed in the old version and betti number valies are plugged in raw into the model interpreter,
however that excel file is from an old model of this current program and contains usable hypotheis and models for the more
recente version of the program.
The current program contains a lot of un finished code and from itterative hypothesizing, some ideas may be untracable, not even I
know what the fuck I was doing, however, one of the bigger goals was to create a functional fiber bundle computation algorithm that 
discretizes a fiber bundle computed from a market indicator space, within the global space fibers should be computed to have a tracable
and non intersecting path with the sub space projection, however none of that was implemented.
Attempts at creating procedural matrix operators that result from market indicators are also present however not fully finished.

some unfinished code is a result of pure math conjecture and the ideas at the time may not be writen on the diagram files.

`DESIGN_RESULTS.md` says what came out of each idea in the two designs.

The program predicts how far the price of bitcoin moves in the next 15 minutes, hour and 24 hours, not in which direction:
nothing that was tried predicts the direction well enough to pay the fees. It never sends orders. The data is public, so no
account or key is needed.

## Start on Windows

1. Keep the project in a folder outside OneDrive. In many computers the Desktop and Documents are inside it, and it would send
   the packages, and the data base after each update, to the internet.
2. If the project came in a ZIP, choose "Unblock" in the properties of the ZIP before extracting it. Without that, Windows warns
   about `start.bat`, as about any program from the internet.
3. Install Python 3.13 from python.org, or 3.12 or 3.14. It must be the x64 one, also on a computer with an ARM processor. Not
   3.15, the one that python.org shows first: the packages can not be installed with it yet. With the Python install manager of
   python.org this step is not needed, `start.bat` asks it for one of these versions.
4. Double click on `start.bat`. The first time it takes some minutes, it puts the packages of the window in the folder `.venv`.

## Start with commands

Use Python 3.12, 3.13 or 3.14, all tested, on Windows the x64 one. The packages can not be installed with 3.11 or older,
and not yet with 3.15. Run every command from the project folder.

    pip install -r requirements.txt
    python The_Market_Oracle.py

## The window

"Update and Predict", the green button, does everything: it downloads the BTCUSDT candles that are missing, computes the
indicators and shows the predictions. It goes back as many days as the list "days to download" says, 50 at first. A number
can also be written there.

With "Keep predictions updated" the window does the same by itself when a candle ends, as long as it is open. If that fails,
it says so below the option and tries again.

"Past Predictions" opens a chart with the predictions that the program would have made in the last days, next to what happened,
and says how many of the last 1000 ranges and prices stayed between their limits. The models of the project were trained before
those candles.

The other buttons do one step at a time:

| Button | What it does |
|---|---|
| Add Raw Data | Downloads the missing candles, of one interval or of all |
| Clear and Import Raw Data | Deletes the stored candles and downloads the chosen days again. It asks first if fewer days would be left |
| Clear and Process Raw Data | Computes all the indicators again |
| Predict Next Candle | Predicts with the candles that are stored |
| Print Meta Data | Writes in the terminal how many candles are stored, and from when to when |
| Print Raw Data, Print Processed Data, Debug 1, 2 and 3 | For who changes the program: the size of the tables in the terminal, and charts of some indicators |

## What the predictions mean

A range is how far the highest price is above the lowest one. About 8 in 10 candles stay between the two limits
that are shown next to it. The price change of the next hour is shown too, but it is not reliable.

"Price" shows between which prices Bitcoin stays until that candle, or those 24 hours, end, also in about 8 of 10 cases.
When it leaves them, it goes up about as often as down. They are not prices where it turns back: orders waiting for that
at these prices did not earn their fees from 2019 to 2026.

The predictions do not know the calendar of the news: in the candle with the US inflation or jobs figures (8:30 in New York)
or with a decision of the Fed (14:00), the range is usually 1.5 to 3 times the predicted one in 1h, and 2.5 to 4.5 times in 15m.
In the 40 decisions of the Fed from 2022 to 2026, the price stayed between the two limits in only 8 of the 1h candles and 2 of the 15m ones.
The window says so from 24 hours before, for the dates published for 2027 (`NEWS` in `The_Market_Oracle.py`, to be extended every year;
in a year without dates the window says that they are missing).
Five minutes after the news, a new prediction already counts the jump: the price then stays between the limits of the 15m candle in about 3 of 4 cases
(82 news from 2022 to 2026). The limits of the hour go on failing often until its end.

When the candle already started, what it moved until the last download counts too: the later in the candle, the closer the prediction
is to what really happens. Then the low limit is what already happened, and about 8 in 10 candles stay below the high one.
"Price" then counts from the last price, and only from that download until the end of the candle: "from 17:43" is its time in UTC.
"Predict Next Candle" downloads nothing: some minutes later, press "Update and Predict" instead.

"(closed)" means that the time of the prediction is over: press "Update and Predict" for a new one.

"---" means that there is no prediction: none was made since the program opened or since the candles changed, it failed,
or its candles were not imported yet. When it fails, a message says why. When only the price change is missing, the reason
is in the terminal.

## Other commands

| Command | What it does |
|---|---|
| `python NeuralNetModule.py` | Trains the models that are missing in `NN`, which needs at least 50 days of candles, and shows a prediction of each one. The errors are only shown for models trained on this computer |
| `python clusterAnalysisModule.py --interval 1h --excel` | Describes the clusters of the indicators, also in a workbook |
| `python backtestModule.py --interval 1h` | Shows whether trading on the predictions would have made money |
| `python forwardTestModule.py` | Asks the same of candles that no backtest had used when the test was fixed. Run it from the tag `forward-test-plan`, from 22 June 2027 on |
| `pip install -r requirements-dev.txt` and `python -m pytest` | Runs the tests |

After a start with `start.bat`, write `.venv\Scripts\python` in place of `python` and `.venv\Scripts\python -m pip` in place of `pip`.
It only installs what the window needs. Training, the backtest, the forward test and the tests need more packages:

    .venv\Scripts\python -m pip install -r requirements.txt

On Windows, TensorFlow also needs the Microsoft Visual C++ Redistributable (x64), that many computers already have.

## Train the models again

The models that come with the project used 1000 days of candles. Trained again with only 50, the range models did worse
than a simple formula, so import 1000 days before training one again.
They age slowly: the error of a range model was about 1% higher after a year and 2% after two, so once a year is enough.
For that, delete the folders of the models in `NN` and run `python NeuralNetModule.py`.

If the window says that the folder of a model must be deleted, `git restore NN/DHL_1h_Q` (with the name of that model)
brings back the one that came with the project, without training. If the project came in a ZIP, copy that folder from it again.

## The forward test

It needs the code as it was when its plan was fixed. This puts that code in a folder of its own, without touching this one:

    git worktree add ../forward-test forward-test-plan
    cd ../forward-test
    python forwardTestModule.py

Without git, download on GitHub the ZIP of the tag `forward-test-plan` and run the last command in its folder.

After the double click on `start.bat`, install all the packages in the first folder, as above. The last command is then
`..\MarketTDA_Bot\.venv\Scripts\python forwardTestModule.py`, with the name of that folder.

That code does not try a failed download again, it stops with a long error. Run it again then: the period is fixed, so
starting over does not change the verdict.
