# The square second layer: which harmonics feed it, how many nodes, how they start

Follows `square_power_layer.md`. Prototype in study code; the package is unchanged. Lab record: study `twist-interactions`, question Q1, exploration only. The supervisor agreed the four items below ("Agreed with the recommendation" for the harmonic rule; "Yes. Let's do that" for the run) and decides what goes into the package.

**Names.** Basic: the defaults of `TwistTS`. Full: Basic fitted, clocks held, every product of harmonics of two different cycles added in one linear solve, level recomputed. Square J: J nodes (w'x)^2 on the signals x of layer 1, w of length 1, head on the terms of Basic, x and the nodes. Basic+ and Full+: with all signals x in the head, as Square has. S: the number of clocks, the year included (2 daily, 3 hourly, 4 with four cycles). [fixed], [auto], [spectrum]: the rule for the harmonics.

@@FINDINGS@@

## Rules, fixed before any forecast error was seen

**1. Harmonics that feed layer 2, and the products of Full** (`layer_rules.py`)

| rule | definition |
| --- | --- |
| fixed | day 4, week 3, month 2, year 2; daily data week 3, year 2 |
| cap | shortest cycle: below half its length in observations (the bound of the search of the package); a longer cycle: at most half its ratio to the next shorter one. A higher harmonic of a long cycle is as fast as a wave around the first harmonic of the shorter one: an interaction, which belongs to layer 2. Hourly 11, 3, 26; daily 3, 26; four cycles 11, 3, 2, 6 |
| cap + auto | within the cap, the harmonics that `harmonics="auto"` chose for the clock in Basic. The year is not in Basic, and that search refuses it: it asks for more than three cycles in the sample, and three years of hours (26,280) are 18 short of three cycles of 8,766. Instead, on all data sets, the same kind of search on the unwarped yearly clock: from the first harmonic, add the one that lowers the training objective most (up to two above the highest), stop four terms after the lowest error over the rolling origins of the study inside the training sample, keep the number with the lowest error. The first harmonic of a clock always stays, as in the package |
| cap + spectrum | within the cap, a harmonic whose periodogram ordinate is more than **10 times the median of its 40 nearest neighbours**. For noise the chance is 2^-10, about 0.001, whatever the level of the spectrum there, so autocorrelation does not decide. The series is the first differences of the training sample cut to whole weeks, so that day and week do not leak. Neighbours lie whole multiples of 1/N from the harmonic, and at least 0.9/N from every harmonic within the cap of any clock. A clock with none keeps its first harmonic |

The rules set only x. The head always has the terms of Basic, all x and the nodes.

**2. Nodes = clocks:** S nodes, against S - 1, S + 1, and the earlier Square-auto (0 to 3 nodes by rolling origins), with the fixed harmonics.

**3. Starts.** Reference: the best of four, by the training objective. (a) The mean of the forecasts of the four starts with S nodes. (b) One start from Full: the weights of its products on the training sample are a symmetric matrix B with empty diagonal blocks, the products add up to x'Bx, and the nodes start at the eigenvectors with the S largest absolute eigenvalues. No new penalty, rate or tolerance. Three measures of spread, fixed harmonics, S nodes, root mean squared difference of forecasts in units of the RMSSE:

* *starts:* every other start from the best;
* *seeds:* two runs of the whole method with other random starts; (b) has none by construction;
* *week:* the training sample against the same without its first week, clocks, alpha and harmonics held. A deterministic start could hide the instability instead of removing it; this measure would show that, and it has a floor, the value of Full. "Nodes held": the part that comes from the head and the level alone.

**4. Two shapes** (last two kinds of `dgp.py`). One profile each of day P, week Q and year Y, inside the harmonics given to the layers.

| family | hourly | daily (P: week) | rank of the table with an empty diagonal |
| --- | --- | --- | --- |
| one shape | PY + PQ + QY | PY | S: 3, daily 2 |
| two shapes | the same + P'Y2 | PY + P'Y2 | S + 2: 5, daily 4 |

P' is the derivative of P, the first-order effect of moving its peak; Y2 is a yearly curve orthogonal to Y. So Y sets the amplitude of the daily profile and Y2 its timing. All parts have the same variance, and the total share is the same in both families (0.06 or 0.2). Series come in pairs from the same seed. Prediction, agreed before: Square S matches Full with one shape and falls clearly short with two, where S + 1 or S + 2 recovers.

A doubt recorded before the pilot (NT20): the nodes also hold products within a cycle, so the diagonal is free where these cost nothing (squares of yearly waves are followed by the level; squares of weekly harmonics 1 to 3 in daily data are weekly harmonics that the head has). For week and year alone, the number of squares needed is then the rank of the block, 1 and 2, and S = 2 can be enough with two shapes. In hourly data the squares of the day and week add harmonics the truth lacks, so the diagonal is only partly free.

## Grid, fixed before the main runs

* **Limits on training steps:** 4 times the default for every arm and for Basic, one limit only: in the last run the default limit moved the mean RMSSE of the squares by at most 0.002.
* **Electricity:** the 121 exploration fits (11 series, 11 origins, 48 hours), random starts of the last run, so Square J [fixed] should repeat its numbers; TBATS from the cache. Square 1 to 5.
* **Simulation:** the cells of the last run: hourly 88 series, daily 512, 1.5 years hourly 40, 1.5 years daily 128, four cycles 28. Square 1 to S + 1. New seed 20270101.
* **Two families:** share 0.06 or 0.2, AR 0 or 0.9, noise 0.02 or 0.2; hourly 5 replications (40 pairs of series), daily 32 (256 pairs). Square 1 to S + 2, start from Full for S to S + 2, fixed harmonics only (they are the true ones).
* **Four starts for every number of nodes** (the last run had two above three nodes).
* **Other rules (auto, spectrum):** Basic+, Full, Full+, Square S with all three ways to start. The number of nodes and the spreads *seeds* and *week* are studied with the fixed harmonics only.
* **Test:** 12 origins 31 days apart, 48 hours or 14 days, as before.
* **Pilot** (RN30, seed 20270100, 4 series of every data set): used for run time only. Nothing was cut and no rule was changed after it.
