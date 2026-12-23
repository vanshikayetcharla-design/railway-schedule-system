# RailSamay

**Train delay prediction and smart scheduling** for one railway route.
Built for IGNITE 2026 (Basic track), Problem Statement 6: *Intelligent Railway Scheduling and Delay Prediction System*.

Trains get delayed and passengers do not know by how much. Delays also spread: one late train makes
the trains behind it late. RailSamay does two things:

1. **Predicts** how late a train will be at the next station, and at every station after that.
2. **Suggests a better schedule** when trains get in each other's way, for example
   "hold the passenger train at Anakapalle for 24 minutes and let the superfast go first".

> **Everything here is sample data.** Station names and distances follow the Visakhapatnam to
> Vijayawada line, but the trains, their timings and the delay history were created for this demo.
> Nothing is live or official railway information.

![Predict delay tab](docs/predict.png)

## Contents

1. [Run it](#1-run-it)
2. [The idea in one minute](#2-the-idea-in-one-minute)
3. [The railway we model](#3-the-railway-we-model)
4. [Part 1: the sample data](#4-part-1-the-sample-data)
5. [Part 2: the delay model](#5-part-2-the-delay-model)
6. [Part 3: the scheduler](#6-part-3-the-scheduler)
7. [The web app, screen by screen](#7-the-web-app-screen-by-screen)
8. [Code tour: which file does what](#8-code-tour-which-file-does-what)
9. [Inputs to try](#9-inputs-to-try)
10. [How the four limitations are solved](#10-how-the-four-limitations-are-solved)
11. [Two-minute demo](#11-two-minute-demo)
12. [Questions judges may ask](#12-questions-judges-may-ask)
13. [Honest limitations and next ideas](#13-honest-limitations-and-next-ideas)
14. [Word list](#14-word-list)

---

## 1. Run it

You need Python 3.10 or newer. No hardware, no API keys, and no internet after the install.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open <http://localhost:5000>. The first start creates the model (about 10 seconds). Later starts are instant.

Other commands:

```bash
python -m railway.network          # print the sample timetable
python -m railway.generate_data    # create the sample dataset again
python -m railway.model            # train again and print the scores
python -m railway.check_samples    # Predict tab: run the 26 sample inputs, compare with recorded answers
python -m railway.check_schedules  # Smart schedule tab: run the 10 sample situations
python -m unittest                 # run the 19 automated checks
PORT=8000 python app.py            # use another port
HOST=0.0.0.0 python app.py         # let other devices on the same Wi-Fi open the app
```

What gets installed (`requirements.txt`): Flask (web server), scikit-learn (machine learning),
pandas and numpy (tables and numbers), joblib (saving the model).

---

## 2. The idea in one minute

There are three parts. Each one feeds the next.

```
 PART 1: DATA                    PART 2: DELAY MODEL                PART 3: SCHEDULER
 one year of sample    ─────►    learns: "given how late the  ───►  moves all trains down the
 journeys (39,420 rows)          train is now, the weather,         route, finds where they block
 data/train_delays.csv           the hour ... how late will it      each other, and decides who
                                 be at the next station?"           should go first
                                        │                                    │
                                        ▼                                    ▼
                                 "Predict delay" tab                 "Smart schedule" tab
```

- **The model answers one small question:** how late will this train be at the *next* station?
  To forecast the whole journey, we ask the same question again and again, station by station.
- **The scheduler handles what the model cannot:** trains blocking each other. Trains cannot
  overtake between stations, so a slow late train can trap a fast train behind it.
- **The app is honest:** it shows a range instead of one fixed number, refuses to guess for
  accidents, and shows which trains lose time when the schedule is changed.

---

## 3. The railway we model

Full scheduling of a real network is very complex, so we take **one route, one direction, 10 stations**.

### Stations

| # | Code | Station | km from start |
|---|---|---|---|
| 0 | VSKP | Visakhapatnam | 0 |
| 1 | DVD | Duvvada | 17 |
| 2 | AKP | Anakapalle | 33 |
| 3 | TUNI | Tuni | 97 |
| 4 | ANV | Annavaram | 113 |
| 5 | SLO | Samalkot | 151 |
| 6 | RJY | Rajahmundry | 201 |
| 7 | TDD | Tadepalligudem | 243 |
| 8 | EE | Eluru | 291 |
| 9 | BZA | Vijayawada | 350 |

Distances are approximate. The stretch between two neighbouring stations is called a **section**.
There are 9 sections.

### Train types

| Type | Speed used | Importance (weight) |
|---|---|---|
| Superfast | 90 km/h | 3 |
| Express | 72 km/h | 2 |
| Passenger | 52 km/h | 1 |

The weight says how much one minute of delay matters. A minute lost by a Superfast counts three
times as much as a minute lost by a Passenger train. This is a choice we made, and you can change
it in `railway/network.py`.

### The 12 sample trains

| Train | Name | Type | Leaves Visakhapatnam | Reaches Vijayawada | Stops |
|---|---|---|---|---|---|
| PS301 | Morning Passenger | Passenger | 05:40 | 13:35 | all 10 |
| EX201 | Coastal Express | Express | 06:10 | 12:11 | 8 |
| SF101 | Kalinga Superfast | Superfast | 06:50 | 11:26 | 3 |
| EX202 | Delta Express | Express | 08:00 | 13:41 | 9 |
| PS302 | Coastal MEMU | Passenger | 09:15 | 17:04 | all 10 |
| SF102 | Krishna Superfast | Superfast | 10:10 | 14:40 | 4 |
| EX203 | Simhachalam Express | Express | 12:30 | 18:07 | 9 |
| SF103 | Dolphin Superfast | Superfast | 14:45 | 19:10 | 4 |
| PS303 | Evening Passenger | Passenger | 15:20 | 23:11 | all 10 |
| EX204 | Araku Link Express | Express | 17:10 | 22:45 | 8 |
| SF104 | Night Superfast | Superfast | 19:30 | 23:55 | 4 |
| EX205 | Night Express | Express | 21:15 | 02:52 | 9 |

The first six are the "morning" group in the app and the last six are the "afternoon and night" group.

### Rules of the railway

- **No overtaking between stations.** A train can pass another train only at a station.
- **6-minute gap.** Two trains on the same section must be at least 6 minutes apart.
- **Halts.** The timetable gives 2 minutes at a normal stop and 5 minutes at Visakhapatnam,
  Rajahmundry and Vijayawada. The shortest possible halt is 1 minute (2 at the big stations).
- **Buffer.** The timetable allows 8% more than the fastest possible running time. This spare
  time is called **buffer** (or slack). A late train uses it to win back time.

### How the timetable is made

We do not type the timetable by hand. `build_timetable()` runs all 12 trains down the route with no
delays and lets the scheduler sort out the clashes. Where a fast train would catch a slow one, the
slow train waits at a station. These become **planned overtakes**, just like on a real railway:

- PS301 halts 18 minutes at Annavaram while EX201 and SF101 pass.
- EX201 halts 12 minutes at Samalkot while SF101 passes.
- PS302 halts 12 minutes at Tuni while SF102 passes.

Run `python -m railway.network` to print the full timetable.

---

## 4. Part 1: the sample data

**File:** `data/train_delays.csv` · **Made by:** `railway/generate_data.py`

Live railway data is hard to get, so we create realistic sample data, as the problem statement suggests.
We pretend every train ran every day of 2025 and write down what happened on every section:

12 trains × 9 sections × 365 days = **39,420 rows**

### One row = one train on one section on one day

| Column | Meaning | Example |
|---|---|---|
| `date`, `day_of_week` | when | 2025-01-01, Wednesday |
| `train_no`, `train_type` | which train | PS301, Passenger |
| `from_station`, `to_station` | which section | VSKP, DVD |
| `segment_km` | length of the section | 17 |
| `sched_dep` | timetable departure from `from_station` | 05:40 |
| `hour` | real clock hour at `from_station` | 5 |
| `weather` | weather at that time | Fog |
| `track_work` | 1 if there is a speed restriction on the section | 0 |
| `slack_min` | buffer the timetable has on this section | 2.4 |
| `delay_prev_min` | **minutes late at the previous station** | 2 |
| `delay_next_min` | **minutes late at the next station (what we predict)** | 7 |
| `special_case`, `special_reason` | 1 and a reason if an accident or breakdown happened | 0 |

### The rules used to create the delays

Each rule is a few lines of plain Python. On every section, the new delay is:

```
delay at next station = delay at previous station
                        − time won back using the buffer
                        + weather slowdown
                        + busy-hour waiting
                        + busy-day boarding
                        + track work
                        + small surprises
```

| Cause | Rule |
|---|---|
| Starting late | 62% of trains start 0 to 2 min late, 33% start a few minutes late (8 on average), 5% start very late (30 on average, like a late incoming train). |
| Winning back time | A late train recovers 60% to 100% of the buffer on that section, never more than its delay. |
| Weather | The run takes longer: Rain +4%, Heat +6%, Heavy Rain +12%, Fog +20%, Storm +35%, with random variation. |
| Busy hours | 07:00 to 10:00 and 17:00 to 20:00 add a little waiting (1.6 min on average, 0.4 at other times). |
| Busy days | On Friday, Sunday and Monday, boarding at a stop adds 0 to 1.6 min. |
| Track work | About 6% of sections have a speed restriction on any day. It adds 3 to 9 min. |
| Small surprises | 8% of the time something small goes wrong (6 min on average). |
| **Special cases** | 0.4% of the time: signal failure (30 to 90 min), cattle run-over (25 to 60), engine failure (60 to 180), accident or track obstruction (90 to 300). |

The weather follows the seasons of coastal Andhra Pradesh: fog on winter nights and mornings
(December to February), heat on summer afternoons (March to June), rain from June to November,
and storms mostly in October and November. Fog exists only between 21:00 and 09:00, and heat only
between 11:00 and 17:00.

All random numbers use a fixed seed, so everyone who runs the code gets exactly the same file.

### What the data looks like afterwards

Average minutes of delay **added on one section**, by weather:

| Storm | Fog | Heavy Rain | Heat | Rain | Clear |
|---|---|---|---|---|---|
| +10.3 | +5.2 | +2.6 | +0.9 | +0.5 | −0.1 |

In clear weather trains win back a little time on average, which is what a timetable buffer is for.

**159 rows are special cases** (44 signal failures, 41 cattle run-overs, 40 accidents or obstructions,
34 engine failures). They add 1 h 42 min on average. Nothing in the other columns can predict them,
so they are flagged and kept out of training.

---

## 5. Part 2: the delay model

**File:** `railway/model.py`

### The question

> This train is X minutes late at this station. How late will it be at the **next** station?

### The inputs (features)

| Input | Why it matters |
|---|---|
| Delay at the previous station | A late train usually stays late. This is by far the strongest input. |
| Time of day | Busy hours mean more waiting. |
| Weather | Fog, rain, storms and heat slow trains down. |
| Day of the week | Some days are more crowded. |
| Train type | Fast and slow trains behave differently. |
| Section length | Bad weather costs more on a long section. |
| Timetable buffer | More buffer means more time can be won back. |
| Track work | A speed restriction adds minutes. |

Weather, day and train type are words, not numbers, so they are turned into 0/1 columns first
(this is called one-hot encoding).

### Training, validation and test

We split the 365 days into three groups:

| Group | Days | Rows | Used for |
|---|---|---|---|
| Training | 255 | 27,432 | the model learns from these |
| Validation | 54 | 5,808 | choosing the best model |
| Test | 56 | 6,021 | the final score, on days nobody has looked at |

**Why split by whole days?** All trains on the same day share the same weather. If rows from one
day sat in both training and test, the model would have seen the answer already and the score
would look better than it really is.

### Which model?

We compare three models against the simplest possible guess: "the delay will stay exactly the same".
A model is only useful if it beats that guess.

| Model | Average error on validation days | Average error on test days |
|---|---|---|
| No model (delay stays the same) | 2.44 min | 2.65 min |
| Linear Regression | 2.12 min | 2.24 min |
| Random Forest | 1.74 min | 1.86 min |
| **Gradient Boosting (chosen)** | **1.62 min** | **1.71 min** |

Gradient Boosting wins on the validation days, so the app uses it. On test days:

- **Average error (MAE) 1.71 minutes.** On average the prediction is off by under two minutes.
- **94.3% of predictions are within 5 minutes** of what happened.
- **R² 0.976.** Do not be too impressed by this number alone: even the "no model" guess gets 0.946,
  because the delay at the next station is mostly the delay at the previous one. The fair
  comparison is the average error: 1.71 against 2.65 minutes, about 35% better.

Linear Regression draws one straight line per input. It cannot learn rules like "a train wins back
time only up to the buffer" or "fog costs more on a long section". Tree models (Random Forest,
Gradient Boosting) can, which is why they score better.

### What the model relies on

We scramble one input at a time and measure how much worse the predictions get.

| Input scrambled | Average error grows by |
|---|---|
| Delay at previous station | +10.05 min |
| Track work | +0.50 min |
| Weather | +0.48 min |
| Timetable buffer | +0.42 min |
| Time of day | +0.11 min |
| Day of week | +0.05 min |
| Section length | +0.04 min |
| Train type | +0.01 min |

### The likely range

Weather is unpredictable, so the app never shows one fixed number alone. It shows, for example,
"29 min late, likely between 25 and 35".

How the range is made: on the validation days we look at how wrong the model was (real delay minus
predicted delay). We do this separately for small, medium and large predictions, and for good and
bad weather, because big delays in storms are harder to predict. The 10th and 90th percentile of
those errors become the bottom and top of the range.

On the test days the range contains the real delay about 90% of the time for the next station.

### The "Why this number?" box

The app explains each prediction in plain words. The method is simple: **change one input back to
normal and see how far the prediction moves.**

- effect of fog = prediction with fog − prediction with clear weather
- effect of track work = prediction with track work − prediction without
- effect of a busy hour = prediction now − prediction at 13:00
- effect of the day = prediction today − prediction on a Wednesday
- whatever is left over is time won back using the buffer (or small usual delays)

Real example from the app (SF101 at Anakapalle, 20 min late, fog, Wednesday):

| Reason | Minutes |
|---|---|
| Already late at the previous station | +20 |
| Fog weather | +11.3 |
| Busy time of day | +2.5 |
| Time made up using timetable buffer | −4.8 |
| **Expected delay at Tuni** | **29** |

Change the weather to Clear and the same train is expected 18 min late at Tuni and only 1 min late
at Vijayawada, because it wins back time on every section.

### The rest of the journey

The model predicts only one station ahead. For the whole journey we chain it:

```
delay now ──► model ──► delay at station 2 ──► model ──► delay at station 3 ──► ... ──► last station
```

Each prediction becomes the "delay at previous station" for the next step. Small errors add up,
so the range gets wider the further ahead we look. (Independent errors add up by their squares, so
the range grows roughly with the square root of the number of stations.) A one-off check on full
journeys in the test days showed the range still held the real delay about 81% of the time nine
stations ahead.

---

## 6. Part 3: the scheduler

**Files:** `railway/scheduler.py` and `dispatch_segment()` in `railway/network.py`

The delay model looks at one train by itself. The scheduler looks at **all trains together**.

### One section: who goes first?

Two trains are waiting to enter the same section. Remember: no overtaking inside the section, and a
6-minute gap.

- Passenger train **P** (weight 1) is ready at minute 0 and needs 60 minutes.
- Superfast **S** (weight 3) is ready at minute 2 and needs 30 minutes.

| | First come, first served | Priority plan |
|---|---|---|
| Order | P first, then S | S first, then P |
| P leaves / arrives | 0 / 60 | 8 / 68 (held 8 min) |
| S leaves / arrives | 6 / **66** (stuck behind P) | 2 / **32** |
| Cost = weight × arrival | 1×60 + 3×66 = **258** | 1×68 + 3×32 = **164** |

With first come, first served, the superfast could finish in 30 minutes but crawls behind the
passenger train and arrives at minute 66. With the priority plan the passenger train waits 8
minutes, loses 8, and the superfast gains 34.

**The priority rule in the code:**

1. Start with the first come, first served order.
2. Try swapping two neighbouring trains.
3. If the total cost (weight × arrival time, added up for all trains) goes down, keep the swap.
4. Repeat until no swap helps.

Two safety rules: holding a train more than about 25 minutes at one station is heavily penalised,
and a train is not held for a faster train that is still far away (the cost would go up, so the
swap is rejected).

### The whole route

`simulate()` moves all trains down the route, one section at a time:

1. **When is each train ready to leave?** Its arrival time plus the shortest halt, but never
   before its timetable departure.
2. **Ask the delay model:** how late would this train reach the next station if nothing blocked
   it? This brings in the weather, hour, day, track work and buffer.
3. **Dispatch:** decide the order (first come, first served, or the priority rule) and apply the
   6-minute gap. A train stuck behind a slower one arrives later than the model alone said.
4. The arrival times become the starting point for the next section.

`compare()` runs this twice, once with each rule, and compares the results.

### From two simulations to suggestions

The app finds every place where one train gets ahead of another in the priority plan but not in the
first come, first served run. Each one becomes a sentence:

> At Anakapalle, hold PS301 Morning Passenger for about 24 min (leave at 07:23 instead of 06:59)
> and let SF101 Kalinga Superfast go first.

If the priority plan is not better, the app says "No changes needed" and suggests nothing.

### Worked example: "Late passenger train"

The morning passenger train PS301 leaves 35 minutes late on a clear Wednesday.

| Train | First come, first served | Priority plan | Change |
|---|---|---|---|
| PS301 Morning Passenger | 2 min late | 39 min late | 37 min later |
| EX201 Coastal Express | 1 min | 1 min | same |
| SF101 Kalinga Superfast | **2 h 17 min late** | 1 min late | 2 h 16 min sooner |
| EX202 Delta Express | 8 min | 1 min | 7 min sooner |
| PS302 Coastal MEMU | 1 min | 1 min | same |
| SF102 Krishna Superfast | 1 min | 1 min | same |
| **Total** | **2 h 30 min** | **44 min** | |

What happened: because PS301 is late, it is no longer at Annavaram when the superfast was planned to
pass it. With first come, first served the superfast follows the slow train all the way to
Vijayawada. The priority plan holds PS301 at Anakapalle for 24 minutes so the superfast gets past
early. The passenger train pays 37 minutes; the superfast saves more than two hours.

![Smart schedule tab](docs/schedule.png)

### Reading the train path chart

- Time runs left to right. Stations run top to bottom.
- Each line is one train. **A steep line is a fast train.**
- **A flat step is a train waiting at a station.**
- Lines can cross only at stations, because that is the only place trains can overtake.
- The dashed grey lines are the timetable. The further a coloured line is to the right of its dashed
  line, the later the train is.

In the top chart (first come, first served) the blue superfast line runs right next to the green
passenger line: it is stuck. In the bottom chart the green line has a flat step at Anakapalle and
the blue line crosses it there.

---

## 7. The web app, screen by screen

### Tab 1: Predict delay

You choose the train, the station it is at, how late it is now, the weather, the day, and whether
there is track work on the next section. You get:

- the expected delay at the next station, with a status label (On time, Slightly late, Late, Very late)
- the likely range, the expected arrival time and the timetable time
- a ready-to-send **message for passengers**
- the **Why this number?** box
- a chart and a table for the rest of the journey

Ticking **"Accident, breakdown or signal failure reported"** shows a "Special case: no prediction"
message instead of a number.

### Tab 2: Smart schedule

You choose a train group (morning, or afternoon and night), the weather, the day, an optional track
work section, and how late each train leaves Visakhapatnam. Ten numbered sample situations fill
these in for you with one click. You get:

- one headline sentence
- four numbers: total delay, trains on time, worst single delay, importance-weighted delay
- the suggested changes for the controller
- the two train path charts
- a table showing which trains gain and which trains pay

### Tab 3: Model and data

The model scores, the model comparison, what the model relies on, the weather effect in the data,
the special cases, sample rows from the dataset, and the honest limitations.

![Model and data tab](docs/model.png)

### Input checks

Wrong values are refused with a clear message, both in the page and on the server:

- a delay must be a number from 0 to 300 minutes (999, −4, "abc" and an empty box are refused)
- train, station, weather, day and train group must be valid choices
- a train can only be delayed in the group it belongs to

### The API behind the page

The page talks to the Python server with four small requests. You can call them yourself.

| Request | What it returns |
|---|---|
| `GET /api/meta` | stations, trains, timetable times, weather and day choices |
| `POST /api/predict` | the forecast for one train |
| `POST /api/schedule` | both simulations, the suggestions and the summary numbers |
| `GET /api/model` | model scores and sample rows |

```bash
curl -X POST http://localhost:5000/api/predict -H "Content-Type: application/json" \
  -d '{"train":"SF101","from":2,"delay":20,"weather":"Fog","day":"Wednesday","track_work":false}'

curl -X POST http://localhost:5000/api/schedule -H "Content-Type: application/json" \
  -d '{"shift":"morning","weather":"Clear","day":"Wednesday","track_work_seg":"none","delays":{"PS301":35}}'
```

`from` is the station number (0 = Visakhapatnam ... 8 = Eluru). `track_work_seg` is `"none"` or a
section number (0 = Visakhapatnam to Duvvada ... 8 = Eluru to Vijayawada).

The page uses plain HTML, CSS and JavaScript. The charts are drawn by our own code, with no chart
library and nothing loaded from the internet, so the demo works offline. It follows the light or
dark setting of the computer and also works on a phone. No personal details are asked for or stored.

---

## 8. Code tour: which file does what

About 1,250 lines of Python and 540 lines of JavaScript.

```
app.py                    web server and input checks
railway/network.py        stations, trains, timetable, and the one-section dispatcher
railway/generate_data.py  creates the sample delay history
railway/model.py          trains, compares, saves and explains the delay model
railway/scheduler.py      whole-route simulator, comparison, suggestions
templates/index.html      the page
static/app.js             page logic and charts
static/style.css          styles (light and dark)
tests/test_railway.py     19 automated checks
railway/check_samples.py  runs the sample inputs through the model and compares with recorded answers
data/train_delays.csv     the sample dataset
data/sample_inputs.csv    26 ready-made inputs for the Predict tab, with the recorded answer for each
railway/check_schedules.py  runs the sample situations through the scheduler and checks the railway rules
data/sample_schedules.csv 10 ready-made situations for the Smart schedule tab
models/                   saved model and scores (created on first start, not in git)
docs/                     screenshots used in this README
```

| File | Main pieces |
|---|---|
| `railway/network.py` | `STATIONS`, `TRAIN_TYPES`, `TRAIN_DEFS` (the data). `dispatch_segment()` decides the order of trains on one section. `build_timetable()` makes the timetable. `trains_in_shift()` picks the morning or evening group. |
| `railway/generate_data.py` | `generate()` creates the rows using the rules in section 4. `weather_at()` limits fog to night and heat to afternoon. `ensure_dataset()` loads the CSV, creating it if missing. |
| `railway/model.py` | `train()` splits the days, trains three models, picks the best, builds the ranges, and saves everything. The `DelayModel` class is what the app uses: `feature_row()` builds one input row, `predict_rows()` predicts, `explain()` makes the "Why this number?" list, `forecast()` chains the predictions to the last station. |
| `railway/check_samples.py` | `make_samples()` picks rows from the unseen test days and saves `data/sample_inputs.csv`. `check()` predicts each row and compares it with the recorded delay. |
| `railway/check_schedules.py` | `read_row()` turns one line of `data/sample_schedules.csv` into scheduler inputs. `rules_hold()` checks order and gap on every section. `describe()` prints what the app shows. |
| `railway/scheduler.py` | `simulate()` runs all trains down the route with one rule. `compare()` runs both rules and builds the suggestions and the summary. |
| `app.py` | Loads the data and model once at start. One function per request. `_delay()`, `_choice()` and `_segment()` are the input checks. |
| `static/app.js` | One block per tab. `drawForecast()` draws the delay chart and `drawGraph()` draws the train path chart. |

### Changing things

| You want to | Change |
|---|---|
| Add or change a train | `TRAIN_DEFS` in `railway/network.py`, then run `python -m railway.generate_data` and `python -m railway.model` |
| Change the importance of train types | `weight` in `TRAIN_TYPES` |
| Change the gap between trains or the longest hold | `HEADWAY_MIN`, `MAX_HOLD_MIN` |
| Change how strong the weather is | `WEATHER_SLOWDOWN` in `railway/generate_data.py`, then generate and train again |
| Use real data | Replace `data/train_delays.csv` with a file that has the same columns, then run `python -m railway.model` |

Restart `python app.py` after any change to the Python files.

---

## 9. Inputs to try

### Predict delay tab

**File:** `data/sample_inputs.csv` holds 26 ready-made inputs. Every row comes from a **test day**,
a day the model never saw while learning, and carries the delay that was really recorded at the
next station. So you can type a row into the app and compare the app's answer with the recorded one.

To check all 26 at once:

```bash
python -m railway.check_samples          # prints app answer, range and recorded value for every row
python -m railway.check_samples --new    # picks a fresh random set of rows first
```

Result for the 26 rows:

| | |
|---|---|
| Average error | 2.1 min |
| Off by 5 minutes or less | 24 of 26 |
| Recorded value inside the likely range | 22 of 26 |

The rows are picked at random, four for each weather type plus two with track work. They are not
hand-picked to look good. The average error here (2.1 min) is higher than the overall 1.71 min
because this sample has as many storm and fog rows as clear ones, and bad weather is harder to predict.

Ten of the rows, including the worst miss (case 16):

| Case | Train | Train is at | Late now | Weather | Day | Track work | App says (range) | Recorded |
|---|---|---|---|---|---|---|---|---|
| 2 | PS301 | Tuni | 31 | Clear | Sunday | no | 31 min (29 to 34) | 30 |
| 6 | SF104 | Anakapalle | 11 | Rain | Monday | no | 10 min (8 to 13) | 10 |
| 8 | EX204 | Samalkot | 31 | Rain | Tuesday | no | 30 min (27 to 32) | 28 |
| 10 | SF101 | Rajahmundry | 26 | Heavy Rain | Wednesday | no | 27 min (23 to 33) | 26 |
| 13 | SF104 | Rajahmundry | 65 | Fog | Tuesday | no | 67 min (64 to 69) | 66 |
| 14 | SF104 | Eluru | 12 | Fog | Saturday | no | 19 min (15 to 23) | 18 |
| 16 | PS301 | Anakapalle | 10 | Fog | Sunday | no | 27 min (23 to 33) | **13** |
| 18 | SF104 | Annavaram | 18 | Storm | Monday | no | 26 min (22 to 32) | 24 |
| 22 | EX203 | Anakapalle | 0 | Heat | Friday | no | 4 min (1 to 7) | 4 |
| 25 | PS303 | Tuni | 0 | Clear | Saturday | yes | 8 min (5 to 11) | 8 |

Case 16 is an honest miss: on that foggy morning the real train lost only 3 minutes on a long
section where fog usually costs much more. No model can know that in advance, which is why the app
shows a range and not a promise.

### Smart schedule tab

**File:** `data/sample_schedules.csv` holds 10 ready-made situations.

```bash
python -m railway.check_schedules        # short table for all 10 situations
python -m railway.check_schedules 1      # full details for situation 1 (any number from 1 to 10)
```

The full details show exactly what the app shows: the four summary numbers for both runs, every
suggestion, and how late each train reaches Vijayawada.

**To try one in the app:** open the Smart schedule tab, set **Trains**, **Weather**, **Day** and
**Track work on**, type the minutes next to the late trains (leave the others at 0), and click
**Compare schedules**. Easier: all 10 situations are numbered one-click buttons at the top of the form.

What to type:

| # | Situation | Trains | Weather | Day | Track work on | Late trains (minutes) |
|---|---|---|---|---|---|---|
| 1 | Late passenger train | Morning | Clear | Wednesday | none | PS301 = 35 |
| 2 | Late express | Morning | Clear | Wednesday | none | EX201 = 30 |
| 3 | Late superfast | Morning | Clear | Thursday | none | SF101 = 45 |
| 4 | Foggy Monday morning | Morning | Fog | Monday | none | PS301 = 20, EX201 = 15 |
| 5 | Track work and a late MEMU | Morning | Rain | Friday | Anakapalle → Tuni | PS302 = 40 |
| 6 | Storm day | Morning | Storm | Saturday | none | EX202 = 25 |
| 7 | Rainy Sunday evening | Afternoon and night | Heavy Rain | Sunday | none | PS303 = 30, EX203 = 90 |
| 8 | Hot afternoon and a late passenger train | Afternoon and night | Heat | Tuesday | none | PS303 = 40 |
| 9 | Evening track work | Afternoon and night | Clear | Friday | Rajahmundry → Tadepalligudem | PS303 = 25, EX204 = 20 |
| 10 | Normal day | Morning | Clear | Wednesday | none | none |

What you should see (first come, first served → priority plan):

| # | Total delay | Trains on time | Worst single delay | Suggestions | First suggestion |
|---|---|---|---|---|---|
| 1 | 2 h 30 min → 44 min | 4 → 5 of 6 | 2 h 17 min → 39 min | 3 | Hold PS301 at Anakapalle 24 min, let SF101 go first |
| 2 | 4 h 9 min → 13 min | 3 → 6 of 6 | 2 h 22 min → 4 min | 2 | Hold EX201 at Anakapalle 12 min, let SF101 go first |
| 3 | 2 h 27 min → 45 min | 4 → 4 of 6 | 2 h 16 min → 25 min | 2 | Hold PS301 at Samalkot 17 min, let SF101 go first |
| 4 | 11 h 3 min → 4 h 57 min | 0 → 0 of 6 | 3 h 9 min → 86 min | 4 | Hold EX201 at Anakapalle 23 min, let SF101 go first |
| 5 | 6 h 21 min → 1 h 48 min | 1 → 1 of 6 | 2 h 56 min → 47 min | 3 | Hold PS302 at Duvvada 13 min, let SF102 go first |
| 6 | 17 h 53 min → 11 h 25 min | 0 → 0 of 6 | 4 h 24 min → 2 h 58 min | 6 | Hold PS301 at Anakapalle 14 min, let EX201 go first |
| 7 | 4 h 51 min → 4 h 30 min | 0 → 0 of 6 | 92 min → 1 h 44 min | 2 | Hold PS303 at Rajahmundry 14 min, let EX204 go first |
| 8 | 1 h 53 min → 88 min | 4 → 3 of 6 | 64 min → 49 min | 1 | Hold PS303 at Rajahmundry 12 min, let EX204 go first |
| 9 | 65 min → 58 min | 3 → 3 of 6 | 39 min → 20 min | 1 | Hold PS303 at Eluru 13 min, let EX204 go first |
| 10 | 6 min → 6 min | 6 → 6 of 6 | 1 min → 1 min | 0 | No changes needed |

**What "accurate" means here.** For the Predict tab we can compare with a recorded answer. For a
schedule there is no recorded answer, because our sample history does not record what a controller
did. So the script checks the railway rules instead, in every run of every situation:

- no train overtakes another between two stations
- trains on the same section stay at least 6 minutes apart
- the priority plan is never worse than first come, first served
- the four summary numbers add up exactly to the train-by-train table

All 10 situations pass. The plan is not magic, and the table shows it: in situation 7 the worst
single delay grows (a passenger train is held so an express can pass), and in situation 8 one fewer
train is on time even though the total delay is lower.

### Quick checks

- Type **999** as the delay: the app refuses it.
- Tick the **incident box**: the app says "no prediction" instead of guessing.
- On the opening screen, change **Fog to Clear**: the delay at the next station drops by about 11 minutes.

---

## 10. How the four limitations are solved

| Limitation in the problem statement | What we did | Where |
|---|---|---|
| 1. Live railway data is hard to get | Created one year of sample delay history (39,420 rows) with rules written in plain Python. | `railway/generate_data.py`, `data/train_delays.csv` |
| 2. Delays have many causes | The model uses the delay at the previous station, time of day, weather and day of the week, plus train type, section length, timetable buffer and track work. | `railway/model.py` |
| 3. Accidents cannot be predicted | 159 rows are flagged `special_case = 1` and never used for training. The app gives a "no prediction" message when an incident is reported. | `generate_data.py`, `model.py`, `app.py` |
| 4. Full scheduling is very complex | One route, one direction, 10 stations, two simple rules (no overtaking between stations, 6-minute gap). | `railway/network.py`, `railway/scheduler.py` |

The bonus tip is followed too: the model predicts only "how late at the next station", a simple
regression model was tried first, and the schedule suggestions give priority to faster trains.

---

## 11. Two-minute demo

1. **The problem (20 s).** "Trains run late, passengers do not know by how much, and one late train
   delays the trains behind it. We predict the delay and suggest a better order of trains."
2. **Predict delay (40 s).** The page opens with SF101 at Anakapalle, 20 minutes late, in fog.
   Show the headline number, the likely range and the "Why this number?" box. Change the weather to
   Clear and click **Predict delay** to show the number drop. Tick the incident box to show that the
   app refuses to guess for accidents.
3. **Smart schedule (45 s).** Click **1. Late passenger train**. Point at the top chart: the blue
   superfast line is stuck right behind the green passenger line. In the bottom chart the passenger
   train waits at Anakapalle (the flat step) and the superfast gets past. Read out the first
   suggestion and the table that shows who gains and who pays.
4. **Honest limitation (15 s).** "Our delay history is sample data, so the scores show that the
   method works, not how it would score on real trains. Next we would plug in real running-status
   data and add the opposite direction."

---

## 12. Questions judges may ask

**Is this real railway data?**
No. Station names and distances follow the real line, but the trains, timings and delay history are
sample data we created. The app says so on every page.

**If you made the data with rules, is the model not just learning your own rules back?**
Yes, and we say so. The data has a lot of randomness, so the model still has to find the patterns
through noise, and it is tested on days it never saw. What the scores prove is that the whole
pipeline works. With real data the same code would run, but the scores would be different.

**Why Gradient Boosting?**
We tried three models and kept the one with the lowest error on validation days. It beats Linear
Regression because delays do not follow straight lines: a train can only win back as much time as
the buffer allows, and fog costs more on a long section.

**R² is 0.976. Is that not too good?**
The delay at the next station is mostly the delay at the previous station, so even guessing "no
change" gets 0.946. The fair comparison is the average error: 1.71 minutes against 2.65.

**What do MAE and "within 5 minutes" mean?**
MAE is the average size of the mistake, in minutes. "Within 5 minutes" is the share of predictions
that were off by 5 minutes or less.

**How do you get the range?**
From the model's own mistakes on validation days: the 10th and 90th percentile of the error, for
similar-sized predictions in similar weather.

**How does the scheduler decide?**
Section by section. It starts with first come, first served and swaps two neighbouring trains
whenever that lowers the total of weight × arrival time. Superfast counts 3, Express 2, Passenger 1.

**Is the schedule the best possible one?**
No. It decides one section at a time, so it is a good rule of thumb, not a proven best schedule.
The app only suggests a plan when it is better than first come, first served.

**Is it fair to passenger trains?**
They usually pay a little so that faster trains are not trapped. The app shows this openly in the
table, limits a hold to about 25 minutes at one station, and the weights can be changed.

**Where is the AI?**
The delay model is machine learning: it learned from 27,432 examples how delays grow and shrink.
The scheduler is a rule-based optimiser that uses the model's predictions.

**What happens in an accident?**
The model does not guess. Such events are flagged in the data, kept out of training, and the app
shows a special-case message.

**What would you do with more time?**
Use real running-status data, live weather for each station, both directions, platform limits, and
passenger alerts through a Telegram bot in Telugu and English.

---

## 13. Honest limitations and next ideas

**Limitations**

- The delay history is generated sample data, not real railway records.
- One route, one direction, 12 invented trains. No platforms, crossings or crew rules.
- The forecast assumes the weather stays the same for the rest of the journey.
- "First come, first served" is a simple comparison point. Real controllers already use priority
  rules, so real savings would be smaller than the demo shows.
- The priority plan decides one section at a time. It is not a proven best schedule.
- The two train groups are simulated separately, so a very late morning train does not affect the
  evening trains.

**Ideas to add next**

- Real data: collect historical running status for this route and retrain.
- Live weather from a free weather API for each station.
- Send the passenger message through a Telegram bot, in Telugu and English.
- Both directions and platform limits at big stations.

**Tests**

`python -m unittest` runs 19 checks: the timetable has no clashes, the dispatcher behaves as in the
example in section 6, the data has the right shape, worse weather gives a bigger predicted delay,
the model beats the simple guess, no train overtakes between stations in any simulation, the plan
is never worse than first come, first served, and wrong inputs are refused.

---

## 14. Word list

| Word | Meaning |
|---|---|
| Section | The track between two neighbouring stations. |
| Delay | Minutes behind the timetable. |
| Buffer (slack) | Spare minutes in the timetable. A late train uses them to win back time. |
| Halt (dwell) | Time a train stands at a station. |
| Headway | The minimum gap between two trains on the same section (6 minutes here). |
| Overtake | One train passing another. Possible only at a station. |
| First come, first served | Whoever is ready first goes first. |
| Weight | How much one minute of delay matters for a train type (3, 2 or 1). |
| Feature | One input to the model, such as weather or hour. |
| Training / validation / test | Days used to learn / to choose the model / to give the final score. |
| MAE | Mean absolute error: the average size of the mistake, in minutes. |
| R² | A score from 0 to 1 for how much of the variation the model explains. |
| Regression | Predicting a number (minutes) instead of a category. |
| Random Forest, Gradient Boosting | Models built from many small decision trees. |
| Special case | An accident, breakdown or signal failure. Kept outside the model. |
