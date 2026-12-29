# Can `shtick()` tell where TwistTS needs cross terms?

Exploration data only; the model code is unchanged and the holdout was not read. Script: `experiments/electricity/shtick_screening.py`; numbers: `shtick_screening.json` (all tables) and `shtick_screening.csv` (one row per series and origin). greybox 1.0.13, from its unreleased branch `stick-interactions` (26a91a2).

## Findings

**`shtick()` finds the right block, but these data cannot show that it knows when to leave it out.** Hourly, the day-by-year block is far above both null references in all 121 windows, and the cross terms help on average in all 11 series. A rule on significance therefore always includes the block, which equals "always Fa". No series here lacks the interaction, so the other half of the question is untested.

| hourly, day-by-year, raw window | GEF14 | New England (10) |
| --- | --- | --- |
| adjusted strength, mean (range over windows) | 0.191 (0.186 to 0.198) | 0.035 (0.015 to 0.052) |
| 95% point of the null, spectrum | 0.0016 | 0.0005 |
| 95% point of the null, weeks | 0.024 | 0.0040 |
| gain in RMSSE of Fa over A (standard error) | 1.328 (0.261) | 0.162 (0.087) |

With the level removed (onestep) the picture is the same: 0.090 against 0.007, null 95% points 0.0009 and 0.0001 (weeks: 0.011 and 0.0008). In every window the observed strength is at least 7 times the 95% point of the more demanding null.

**The strength separates GEF14 from New England and little else.**

* Over the 11 series means, the correlation of strength and gain is 0.99, but that is two groups of points. Over all fits it is 0.66 (0.19 in ranks).
* Among the ten New England series it is 0.85 with a 90% interval of -0.39 to 0.95; over single New England fits 0.07; within a series over the origins -0.26 (-0.56 to 0.13). The strength hardly moves from origin to origin, while the gain does.
* So the strength may say how large the gain is for a series. It does not say at which origin the terms will help.

**Threshold.** Any x below 0.015 raw (0.004 onestep) includes every window. Raising it only loses accuracy: at 0.028 raw the mean RMSSE is 0.012 (0.005) worse than always including, at 0.035 0.074 (0.038) worse, because the New England fits left out would have gained too. The defensible range is from the null up to the weakest strength seen to go with a gain: about 0.004 to 0.015 raw, 0.001 to 0.004 onestep. Nothing was observed inside this range, so it is a gap between "no interaction" (simulated) and "helps" (two independent series), not an estimate. The null 95% point depends on the series (0.024 raw in GEF14 with weeks), so a fixed x is not safe on the raw window.

**The other hourly blocks.**

* Day-by-week is above the null in every window (raw 0.004 in GEF14, 0.009 to 0.020 in New England). The default search of TwistTS already looks for these terms.
* Week-by-year, week-by-trend and year-by-trend on the raw window look like something (up to 0.015) and are mostly what autocorrelated noise gives: in GEF14 none of the three exceeds the spectrum null in any window. In New England week-by-year does in 76% of the raw windows; with the level removed its strength is at most 0.00004, significant in 62% of the windows and of no practical size. Significance alone is not enough: a floor on the size is needed.
* Day-by-trend (profiles that change from one year to the next) is small everywhere: at most 0.0011 on average, in VT.

**Daily data: not a usable signal.** The week-by-year block with the level removed is above the spectrum null in 94% of the New England windows (0.044 against 0.020) and in none of GEF14 (0.002 against 0.019). The gains point the same way, 0.041 (0.032) and 0.004 (0.023), but neither is established. Over the windows the relation is, if anything, reversed: the quarter with the highest strength has a mean gain of -0.044. On the raw window the block is hidden by the variation of the level (above the null in 55%).

**The p-values of the ANOVA table are not usable.** They assume independent residuals; the lag 1 autocorrelation of the residuals is 0.96 to 0.98 raw and 0.35 to 0.46 onestep. Under the spectrum null, where there is no interaction, the F-test at 5% rejects day-by-year in 56% to 67% of the surrogates raw and in 92% to 100% onestep, and the raw week-by-year block always. It can also err the other way: with the level removed, low-frequency blocks are almost never rejected. The adjusted strength has the same fault, but its error is small in size (null median of day-by-year at most 0.0006 with the spectrum null, 0.010 with weeks).

**The null is itself only approximate.** Applied to its own surrogates, the spectrum null finds day-by-year in 13% to 17% of the hourly windows instead of 5% (other hourly blocks: 0% to 8%), as the spectrum near a daily line rests on about a dozen frequencies. A borderline result should not be trusted; the ones above are not borderline. Widths of 6 and 24 instead of 12 change no conclusion.

**Which level to remove.** Not the level of the hourly fit of A at the same time: with alpha at its bound, y less that level is the fitted waves of A, and the day-by-year strength is 0.0000 in all series, GEF14 included. The interaction is in the level. One step earlier (y less the previous level) keeps it. A centred moving average over one day needs no fit and gives the same conclusions as onestep.

**`stick()` and `shtick()` agree on day-by-week in order, not in size** (lags 24 and 168, three origins per series). The correlation over the series is 0.97 raw and 0.95 onestep; the strength of `shtick()` is 78% of that of `stick()` raw (69% to 88%) and 70% onestep (49% in GEF14, 81% at most). With all harmonics it is 85% and 82%: the rest is split differently, as the day of the week is a step function in one and a curve in the other. Adding the yearly lag to `shtick()` changes it little. The day-by-trend block of `stick()`, where the trend is 104 weeks, picks up the seasonal change of the daily profile without a yearly cycle: 0.205 in GEF14 and 0.022 to 0.054 in New England, in line with day-by-year.

**Cost.** One `shtick()` call with three cycles on a two-year hourly window: 0.14 to 0.26 s on one thread and about 60 MB more memory. 499 surrogates at a fixed design cost a second or so if the orthogonal basis is reused, as here; calling `shtick()` 499 times would take 1 to 2 minutes. `stick()` with lags 24 and 168: 33 s alone (about 113 s with six at a time) and 1.7 GB, because of a trend with 104 weeks.

## Proposal (not implemented)

Compute `shtick(x, periods, interactions=True)` on the training window with the previous value of the level removed (onestep, from the ordinary fit) and take, for each seasonal-by-seasonal block, its adjusted strength and the 95% point of the same strength under surrogates with the main effects and the smoothed spectrum of the residuals but no interaction. Add the whole block, by the one linear solve at held clocks (Fa), when the strength exceeds both this point and a floor of 0.001; ignore the p-values of the table. On these data the rule adds day-by-year in all hourly windows, never week-by-year, and also day-by-week, whose forced block was never tried. The floor was chosen after seeing these results, and leaving a block out has not been validated for hourly data. To validate: series without a day-by-year interaction (or with a weak one, between 0.001 and 0.004), other kinds of data, and the holdout only once the rule is fixed. If such series show that adding an unneeded block costs nothing, the simpler rule "always add day-by-year when there are two years of data" is as good and needs no screening.

## Limits

* About two independent series, one year of origins each. Two-year windows one to five weeks apart overlap almost fully, so windows are not independent evidence and the intervals, which resample origins, are too narrow for statements about new series.
* The question came from forecast errors at these same origins, and the gains were known when the specification was written; the strengths were not.
* With two cycles in the window, "yearly" means that two years agree. The trend has two levels only.
* The nulls assume residuals that are stationary (spectrum) or independent between weeks (weeks).
* No significance test was made of the relation between strength and gain beyond the intervals given.

## Specification, fixed before any strength was related to a forecast error

Committed as the docstring of the script (4fdecd1) before the strengths were computed, and not changed. Later edits of the script concern the printing of tables only.

* **Windows:** those at which A, C and Fa are cached: 11 series, 11 hourly origins (48 hours) and 50 daily ones (14 days).
* **`shtick()`:** 3 harmonics (the default) for every lag; lags 24, 168, 8766 and 7, 365.25. Sensitivity with 4, 3, 2 (daily 3, 2): nearly the same raw, a little higher onestep hourly and lower daily.
* **Inputs:** raw (primary); onestep, y less the previous level and the drift of arm A (refitted, it repeats the cached forecasts); ma, y less its centred daily (weekly) average; level, y less the level at the same time, as a demonstration.
* **Null "spectrum" (primary):** fitted main effects plus Gaussian noise with the spectrum of the residuals of the whole model, filled in at the frequencies of the model from 12 neighbours on each side. The neighbours of the yearly sidebands of a daily line are changes of the profile that are as slow but not yearly. Plain phase randomisation of the residuals from the main effects would keep the interaction, since it keeps the periodogram.
* **Null "weeks":** main effects plus the residuals from them in whole weeks in random order. Keeps day-by-week, so it is no null for that block. The specification expected it to be the more lenient null; for day-by-year it is the more demanding one, as the shuffled residuals still contain the size of the interaction.
* **Draws:** 499 surrogates per window; the smallest possible p is 0.002.
* **Rule stated in advance:** include the block when it exceeds the 95% point of the spectrum null. **Primary gain:** A less Fa.

## How to read the tables

"Above null 95%": share of windows with p of 0.05 or less. "Less always": loss in RMSSE against adding the block everywhere. In the tables of rules, thresholds are the deciles of the observed strength. "level" has no residuals to speak of, hence no autocorrelation.

<!-- tables below are written by shtick_screening.py evaluate -->

## Hourly data: 11 series x 11 windows

### Adjusted strength, raw: mean over origins (standard deviation)

|  | day:week | day:year | week:year | day:trend | week:trend | year:trend |
| --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 0.00356 (0.00070) | 0.19143 (0.00339) | 0.00577 (0.00097) | 0.00018 (0.00029) | 0.00147 (0.00080) | 0.01479 (0.00280) |
| ME | 0.01094 (0.00019) | 0.02884 (0.00073) | 0.00450 (0.00094) | 0.00009 (0.00010) | 0.00033 (0.00016) | 0.00821 (0.00213) |
| NH | 0.01127 (0.00027) | 0.03218 (0.00098) | 0.00883 (0.00326) | 0.00004 (0.00003) | 0.00091 (0.00046) | 0.00502 (0.00163) |
| VT | 0.01195 (0.00025) | 0.01620 (0.00145) | 0.00811 (0.00207) | 0.00111 (0.00032) | 0.00082 (0.00045) | 0.00505 (0.00134) |
| CT | 0.01256 (0.00042) | 0.04869 (0.00222) | 0.00869 (0.00282) | 0.00013 (0.00007) | 0.00061 (0.00049) | 0.00878 (0.00283) |
| RI | 0.01209 (0.00044) | 0.03955 (0.00264) | 0.00844 (0.00244) | 0.00012 (0.00006) | 0.00036 (0.00035) | 0.01030 (0.00308) |
| SEMASS | 0.00860 (0.00039) | 0.04675 (0.00127) | 0.00912 (0.00362) | 0.00031 (0.00006) | 0.00043 (0.00033) | 0.00975 (0.00212) |
| WCMASS | 0.01388 (0.00056) | 0.03327 (0.00095) | 0.01044 (0.00349) | 0.00016 (0.00008) | 0.00075 (0.00041) | 0.00814 (0.00289) |
| NEMASSBOST | 0.01971 (0.00079) | 0.02962 (0.00091) | 0.01302 (0.00507) | 0.00003 (0.00003) | 0.00083 (0.00057) | 0.00721 (0.00151) |
| MASS | 0.01444 (0.00063) | 0.03535 (0.00094) | 0.01120 (0.00426) | 0.00012 (0.00006) | 0.00066 (0.00042) | 0.00820 (0.00195) |
| TOTAL | 0.01317 (0.00044) | 0.03763 (0.00117) | 0.00937 (0.00328) | 0.00011 (0.00007) | 0.00059 (0.00036) | 0.00762 (0.00211) |

### Adjusted strength, onestep: mean over origins (standard deviation)

|  | day:week | day:year | week:year | day:trend | week:trend | year:trend |
| --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 0.00790 (0.00238) | 0.09028 (0.00354) | 0.00000 (0.00000) | 0.00011 (0.00014) | 0.00001 (0.00001) | 0.00000 (0.00000) |
| ME | 0.01173 (0.00149) | 0.00594 (0.00021) | 0.00000 (0.00000) | 0.00001 (0.00002) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| NH | 0.01557 (0.00415) | 0.00632 (0.00014) | 0.00000 (0.00000) | 0.00001 (0.00000) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| VT | 0.01544 (0.00110) | 0.00445 (0.00024) | 0.00000 (0.00000) | 0.00015 (0.00005) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| CT | 0.01822 (0.00677) | 0.00943 (0.00037) | 0.00001 (0.00001) | 0.00003 (0.00001) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| RI | 0.02023 (0.00557) | 0.00837 (0.00030) | 0.00001 (0.00001) | 0.00003 (0.00001) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| SEMASS | 0.01330 (0.00506) | 0.00942 (0.00030) | 0.00001 (0.00001) | 0.00007 (0.00001) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| WCMASS | 0.02159 (0.00103) | 0.00711 (0.00036) | 0.00001 (0.00001) | 0.00004 (0.00001) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| NEMASSBOST | 0.02965 (0.00661) | 0.00607 (0.00023) | 0.00002 (0.00001) | 0.00002 (0.00000) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| MASS | 0.02267 (0.00101) | 0.00717 (0.00026) | 0.00001 (0.00001) | 0.00003 (0.00001) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| TOTAL | 0.01973 (0.00117) | 0.00731 (0.00024) | 0.00001 (0.00001) | 0.00003 (0.00001) | 0.00000 (0.00000) | 0.00000 (0.00000) |

### Adjusted strength, ma: mean over origins (standard deviation)

|  | day:week | day:year | week:year | day:trend | week:trend | year:trend |
| --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 0.01017 (0.00172) | 0.46831 (0.00280) | 0.00000 (0.00000) | 0.00058 (0.00077) | 0.00000 (0.00001) | 0.00000 (0.00000) |
| ME | 0.01505 (0.00021) | 0.03858 (0.00099) | 0.00000 (0.00000) | 0.00015 (0.00014) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| NH | 0.01642 (0.00023) | 0.04993 (0.00167) | 0.00001 (0.00001) | 0.00013 (0.00005) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| VT | 0.01895 (0.00072) | 0.02773 (0.00253) | 0.00000 (0.00000) | 0.00193 (0.00061) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| CT | 0.02095 (0.00030) | 0.08731 (0.00360) | 0.00002 (0.00001) | 0.00032 (0.00013) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| RI | 0.02068 (0.00030) | 0.07271 (0.00371) | 0.00002 (0.00001) | 0.00031 (0.00012) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| SEMASS | 0.01533 (0.00031) | 0.08431 (0.00335) | 0.00001 (0.00001) | 0.00063 (0.00012) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| WCMASS | 0.02409 (0.00065) | 0.06168 (0.00264) | 0.00001 (0.00001) | 0.00039 (0.00016) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| NEMASSBOST | 0.03225 (0.00066) | 0.05531 (0.00191) | 0.00008 (0.00001) | 0.00014 (0.00007) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| MASS | 0.02413 (0.00058) | 0.06457 (0.00246) | 0.00004 (0.00001) | 0.00031 (0.00012) | 0.00000 (0.00000) | 0.00000 (0.00000) |
| TOTAL | 0.02093 (0.00035) | 0.06452 (0.00243) | 0.00002 (0.00001) | 0.00026 (0.00012) | 0.00000 (0.00000) | 0.00000 (0.00000) |

### Against the null 'spectrum', raw

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, day:week | 0.0036 | 0.0000 | 0.0002 | 1.0000 | 0.0020 | 1.0000 | 0.0255 |
| GEF14, day:year | 0.1914 | 0.0006 | 0.0016 | 1.0000 | 0.0020 | 1.0000 | 0.6748 |
| GEF14, week:year | 0.0058 | 0.0073 | 0.0125 | 0.0000 | 0.7320 | 1.0000 | 1.0000 |
| GEF14, day:trend | 0.0002 | 0.0001 | 0.0006 | 0.1818 | 1.0000 | 0.3636 | 0.3256 |
| GEF14, week:trend | 0.0015 | 0.0010 | 0.0034 | 0.0000 | 0.4500 | 1.0000 | 0.9503 |
| GEF14, year:trend | 0.0148 | 0.0129 | 0.0298 | 0.0000 | 0.4460 | 1.0000 | 1.0000 |
| New England, day:week | 0.0129 | 0.0000 | 0.0001 | 1.0000 | 0.0020 | 1.0000 | 0.0256 |
| New England, day:year | 0.0348 | 0.0002 | 0.0005 | 1.0000 | 0.0020 | 1.0000 | 0.5625 |
| New England, week:year | 0.0092 | 0.0036 | 0.0062 | 0.7636 | 0.0210 | 1.0000 | 1.0000 |
| New England, day:trend | 0.0002 | 0.0000 | 0.0002 | 0.3455 | 0.1070 | 0.7091 | 0.2380 |
| New England, week:trend | 0.0006 | 0.0005 | 0.0017 | 0.0182 | 0.4570 | 0.9545 | 0.9577 |
| New England, year:trend | 0.0078 | 0.0060 | 0.0139 | 0.1182 | 0.3360 | 1.0000 | 0.9999 |

### Against the null 'weeks', raw

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, day:year | 0.1914 | 0.0101 | 0.0236 | 1.0000 | 0.0020 | 1.0000 | 0.9964 |
| GEF14, week:year | 0.0058 | 0.0074 | 0.0123 | 0.0000 | 0.7000 | 1.0000 | 1.0000 |
| GEF14, day:trend | 0.0002 | 0.0008 | 0.0073 | 0.0000 | 1.0000 | 0.3636 | 0.6872 |
| GEF14, week:trend | 0.0015 | 0.0010 | 0.0034 | 0.0000 | 0.3840 | 1.0000 | 0.9211 |
| GEF14, year:trend | 0.0148 | 0.0065 | 0.0147 | 0.4545 | 0.0780 | 1.0000 | 0.9995 |
| New England, day:year | 0.0348 | 0.0018 | 0.0040 | 1.0000 | 0.0020 | 1.0000 | 0.9900 |
| New England, week:year | 0.0092 | 0.0042 | 0.0074 | 0.4909 | 0.0560 | 1.0000 | 1.0000 |
| New England, day:trend | 0.0002 | 0.0002 | 0.0013 | 0.1000 | 0.5750 | 0.7091 | 0.6371 |
| New England, week:trend | 0.0006 | 0.0005 | 0.0020 | 0.0000 | 0.5000 | 0.9545 | 0.9555 |
| New England, year:trend | 0.0078 | 0.0029 | 0.0066 | 0.7000 | 0.0250 | 1.0000 | 0.9998 |

### Against the null 'spectrum 6', raw

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, day:week | 0.0036 | 0.0000 | 0.0002 | 1.0000 | 0.0020 | 1.0000 | 0.0313 |
| GEF14, day:year | 0.1914 | 0.0007 | 0.0018 | 1.0000 | 0.0020 | 1.0000 | 0.7258 |
| GEF14, week:year | 0.0058 | 0.0076 | 0.0130 | 0.0000 | 0.7820 | 1.0000 | 1.0000 |
| GEF14, day:trend | 0.0002 | 0.0000 | 0.0005 | 0.1818 | 1.0000 | 0.3636 | 0.2536 |
| GEF14, week:trend | 0.0015 | 0.0010 | 0.0031 | 0.0000 | 0.4500 | 1.0000 | 0.9506 |
| GEF14, year:trend | 0.0148 | 0.0101 | 0.0232 | 0.0000 | 0.2540 | 1.0000 | 1.0000 |
| New England, day:week | 0.0129 | 0.0000 | 0.0002 | 1.0000 | 0.0020 | 1.0000 | 0.1177 |
| New England, day:year | 0.0348 | 0.0002 | 0.0005 | 1.0000 | 0.0020 | 1.0000 | 0.5224 |
| New England, week:year | 0.0092 | 0.0039 | 0.0069 | 0.5000 | 0.0490 | 1.0000 | 1.0000 |
| New England, day:trend | 0.0002 | 0.0000 | 0.0002 | 0.5091 | 0.0480 | 0.7091 | 0.2090 |
| New England, week:trend | 0.0006 | 0.0006 | 0.0022 | 0.0818 | 0.5210 | 0.9545 | 0.9531 |
| New England, year:trend | 0.0078 | 0.0057 | 0.0141 | 0.0818 | 0.2230 | 1.0000 | 0.9999 |

### Against the null 'spectrum 24', raw

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, day:week | 0.0036 | 0.0000 | 0.0003 | 1.0000 | 0.0020 | 1.0000 | 0.0408 |
| GEF14, day:year | 0.1914 | 0.0006 | 0.0016 | 1.0000 | 0.0020 | 1.0000 | 0.6925 |
| GEF14, week:year | 0.0058 | 0.0090 | 0.0155 | 0.0000 | 0.8340 | 1.0000 | 1.0000 |
| GEF14, day:trend | 0.0002 | 0.0000 | 0.0005 | 0.1818 | 1.0000 | 0.3636 | 0.2851 |
| GEF14, week:trend | 0.0015 | 0.0013 | 0.0046 | 0.0000 | 0.5080 | 1.0000 | 0.9616 |
| GEF14, year:trend | 0.0148 | 0.0112 | 0.0262 | 0.0000 | 0.3720 | 1.0000 | 0.9998 |
| New England, day:week | 0.0129 | 0.0000 | 0.0000 | 1.0000 | 0.0020 | 1.0000 | 0.0048 |
| New England, day:year | 0.0348 | 0.0001 | 0.0004 | 1.0000 | 0.0020 | 1.0000 | 0.4223 |
| New England, week:year | 0.0092 | 0.0033 | 0.0056 | 0.9727 | 0.0060 | 1.0000 | 1.0000 |
| New England, day:trend | 0.0002 | 0.0000 | 0.0001 | 0.3818 | 0.0920 | 0.7091 | 0.1945 |
| New England, week:trend | 0.0006 | 0.0004 | 0.0015 | 0.0455 | 0.4180 | 0.9545 | 0.9549 |
| New England, year:trend | 0.0078 | 0.0046 | 0.0106 | 0.1818 | 0.1660 | 1.0000 | 0.9999 |

### Against the null 'spectrum', onestep

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, day:week | 0.0079 | 0.0001 | 0.0003 | 1.0000 | 0.0020 | 1.0000 | 0.5588 |
| GEF14, day:year | 0.0903 | 0.0006 | 0.0009 | 1.0000 | 0.0020 | 1.0000 | 0.9995 |
| GEF14, week:year | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0024 |
| GEF14, day:trend | 0.0001 | 0.0001 | 0.0003 | 0.1818 | 0.8040 | 0.5455 | 0.7770 |
| GEF14, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.3636 | 0.2200 | 0.0000 | 0.0118 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, day:week | 0.0188 | 0.0000 | 0.0000 | 1.0000 | 0.0020 | 1.0000 | 0.0689 |
| New England, day:year | 0.0072 | 0.0001 | 0.0001 | 1.0000 | 0.0020 | 1.0000 | 0.9211 |
| New England, week:year | 0.0000 | 0.0000 | 0.0000 | 0.6182 | 0.0060 | 0.2364 | 0.0009 |
| New England, day:trend | 0.0000 | 0.0000 | 0.0000 | 0.5091 | 0.0490 | 0.9545 | 0.4709 |
| New England, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0035 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

### Against the null 'weeks', onestep

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, day:year | 0.0903 | 0.0048 | 0.0109 | 1.0000 | 0.0020 | 1.0000 | 1.0000 |
| GEF14, week:year | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| GEF14, day:trend | 0.0001 | 0.0004 | 0.0032 | 0.0000 | 0.8440 | 0.5455 | 0.8058 |
| GEF14, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.6364 | 0.0180 | 0.0000 | 0.0000 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, day:year | 0.0072 | 0.0004 | 0.0008 | 1.0000 | 0.0020 | 1.0000 | 0.9999 |
| New England, week:year | 0.0000 | 0.0000 | 0.0000 | 0.6182 | 0.0020 | 0.2364 | 0.0000 |
| New England, day:trend | 0.0000 | 0.0000 | 0.0002 | 0.0545 | 0.6190 | 0.9545 | 0.8132 |
| New England, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0002 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

### Against the null 'spectrum 6', onestep

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, day:week | 0.0079 | 0.0001 | 0.0003 | 1.0000 | 0.0020 | 1.0000 | 0.6373 |
| GEF14, day:year | 0.0903 | 0.0006 | 0.0010 | 1.0000 | 0.0020 | 1.0000 | 0.9998 |
| GEF14, week:year | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0066 |
| GEF14, day:trend | 0.0001 | 0.0001 | 0.0002 | 0.1818 | 0.7100 | 0.5455 | 0.7067 |
| GEF14, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.0909 | 0.2380 | 0.0000 | 0.0310 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, day:week | 0.0188 | 0.0000 | 0.0000 | 1.0000 | 0.0020 | 1.0000 | 0.2409 |
| New England, day:year | 0.0072 | 0.0001 | 0.0001 | 1.0000 | 0.0020 | 1.0000 | 0.9099 |
| New England, week:year | 0.0000 | 0.0000 | 0.0000 | 0.5909 | 0.0180 | 0.2364 | 0.0035 |
| New England, day:trend | 0.0000 | 0.0000 | 0.0000 | 0.7000 | 0.0120 | 0.9545 | 0.3421 |
| New England, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0109 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

### Against the null 'spectrum 24', onestep

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, day:week | 0.0079 | 0.0001 | 0.0003 | 1.0000 | 0.0020 | 1.0000 | 0.5779 |
| GEF14, day:year | 0.0903 | 0.0005 | 0.0009 | 1.0000 | 0.0020 | 1.0000 | 0.9996 |
| GEF14, week:year | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0024 |
| GEF14, day:trend | 0.0001 | 0.0001 | 0.0002 | 0.1818 | 0.7540 | 0.5455 | 0.7389 |
| GEF14, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.1818 | 0.2260 | 0.0000 | 0.0197 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, day:week | 0.0188 | 0.0000 | 0.0000 | 1.0000 | 0.0020 | 1.0000 | 0.0282 |
| New England, day:year | 0.0072 | 0.0000 | 0.0001 | 1.0000 | 0.0020 | 1.0000 | 0.8755 |
| New England, week:year | 0.0000 | 0.0000 | 0.0000 | 0.6182 | 0.0040 | 0.2364 | 0.0003 |
| New England, day:trend | 0.0000 | 0.0000 | 0.0000 | 0.5818 | 0.0310 | 0.9545 | 0.4296 |
| New England, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0024 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

### Against the null 'spectrum', ma

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, day:week | 0.0102 | 0.0011 | 0.0028 | 1.0000 | 0.0020 | 1.0000 | 0.9541 |
| GEF14, day:year | 0.4683 | 0.0047 | 0.0085 | 1.0000 | 0.0020 | 1.0000 | 1.0000 |
| GEF14, week:year | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| GEF14, day:trend | 0.0006 | 0.0006 | 0.0024 | 0.0000 | 0.9000 | 0.8182 | 0.8891 |
| GEF14, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0046 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, day:week | 0.0209 | 0.0002 | 0.0005 | 1.0000 | 0.0020 | 1.0000 | 0.9416 |
| New England, day:year | 0.0607 | 0.0008 | 0.0015 | 1.0000 | 0.0020 | 1.0000 | 1.0000 |
| New England, week:year | 0.0000 | 0.0000 | 0.0000 | 0.7455 | 0.0060 | 0.1636 | 0.0017 |
| New England, day:trend | 0.0005 | 0.0001 | 0.0004 | 0.3273 | 0.1130 | 1.0000 | 0.8761 |
| New England, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0108 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

### Against the null 'weeks', ma

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, day:year | 0.4683 | 0.0250 | 0.0584 | 1.0000 | 0.0020 | 1.0000 | 0.9998 |
| GEF14, week:year | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| GEF14, day:trend | 0.0006 | 0.0021 | 0.0178 | 0.0000 | 0.8220 | 0.8182 | 0.7845 |
| GEF14, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.2727 | 1.0000 | 0.0000 | 0.0000 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, day:year | 0.0607 | 0.0035 | 0.0075 | 1.0000 | 0.0020 | 1.0000 | 1.0000 |
| New England, week:year | 0.0000 | 0.0000 | 0.0000 | 0.7455 | 0.0020 | 0.1636 | 0.0000 |
| New England, day:trend | 0.0005 | 0.0003 | 0.0022 | 0.1000 | 0.5800 | 1.0000 | 0.8881 |
| New England, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0005 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

### Against the null 'spectrum 6', ma

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, day:week | 0.0102 | 0.0012 | 0.0029 | 1.0000 | 0.0020 | 1.0000 | 0.9576 |
| GEF14, day:year | 0.4683 | 0.0050 | 0.0091 | 1.0000 | 0.0020 | 1.0000 | 1.0000 |
| GEF14, week:year | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| GEF14, day:trend | 0.0006 | 0.0005 | 0.0021 | 0.0000 | 0.8500 | 0.8182 | 0.8719 |
| GEF14, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0053 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, day:week | 0.0209 | 0.0003 | 0.0008 | 1.0000 | 0.0020 | 1.0000 | 0.9839 |
| New England, day:year | 0.0607 | 0.0008 | 0.0015 | 1.0000 | 0.0020 | 1.0000 | 1.0000 |
| New England, week:year | 0.0000 | 0.0000 | 0.0000 | 0.7364 | 0.0100 | 0.1636 | 0.0034 |
| New England, day:trend | 0.0005 | 0.0001 | 0.0004 | 0.4909 | 0.0580 | 1.0000 | 0.8086 |
| New England, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0137 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

### Against the null 'spectrum 24', ma

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, day:week | 0.0102 | 0.0012 | 0.0030 | 1.0000 | 0.0020 | 1.0000 | 0.9590 |
| GEF14, day:year | 0.4683 | 0.0047 | 0.0086 | 1.0000 | 0.0020 | 1.0000 | 1.0000 |
| GEF14, week:year | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| GEF14, day:trend | 0.0006 | 0.0006 | 0.0023 | 0.0909 | 0.8780 | 0.8182 | 0.8756 |
| GEF14, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.0909 | 1.0000 | 0.0000 | 0.0049 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, day:week | 0.0209 | 0.0001 | 0.0004 | 1.0000 | 0.0020 | 1.0000 | 0.9011 |
| New England, day:year | 0.0607 | 0.0007 | 0.0012 | 1.0000 | 0.0020 | 1.0000 | 1.0000 |
| New England, week:year | 0.0000 | 0.0000 | 0.0000 | 0.7455 | 0.0070 | 0.1636 | 0.0026 |
| New England, day:trend | 0.0005 | 0.0001 | 0.0003 | 0.3545 | 0.1090 | 1.0000 | 0.8625 |
| New England, week:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0096 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

### Size of the test with the spectrum null at 5%: share of surrogates found significant

|  | day:week | day:year | week:year | day:trend | week:trend | year:trend |
| --- | --- | --- | --- | --- | --- | --- |
| raw | 0.0744 | 0.1570 | 0.0579 | 0.0579 | 0.0826 | 0.0826 |
| onestep | 0.0413 | 0.1322 | 0.0083 | 0.0744 | 0.0331 | 0.0000 |
| ma | 0.0744 | 0.1736 | 0.0248 | 0.0496 | 0.0496 | 0.0000 |

### day:year by input and orders: mean strength, and lag 1 autocorrelation of the residuals

|  | 3 harmonics | orders of arm C | lag 1 |
| --- | --- | --- | --- |
| raw, GEF14 | 0.1914 | 0.1921 | 0.9784 |
| raw, New England | 0.0348 | 0.0357 | 0.9596 |
| onestep, GEF14 | 0.0903 | 0.0981 | 0.4577 |
| onestep, New England | 0.0072 | 0.0093 | 0.3459 |
| ma, GEF14 | 0.4683 | 0.4699 | 0.8867 |
| ma, New England | 0.0607 | 0.0621 | 0.7856 |
| level, GEF14 | 0.0000 | 0.0000 | nan |
| level, New England | 0.0000 | 0.0000 | nan |

### Correlation of the day:year strength (raw) with the gain of Fa over A

|  | correlation | 5% | 95% |
| --- | --- | --- | --- |
| all fits | 0.663 | 0.496 | 0.824 |
| all fits, ranks | 0.186 | 0.025 | 0.357 |
| means of the 11 series | 0.994 | 0.973 | 0.998 |
| means of the 10 New England series | 0.848 | -0.391 | 0.946 |
| GEF14, over origins | 0.342 | 0.046 | 0.664 |
| New England, all fits | 0.068 | -0.066 | 0.216 |
| New England, within series | -0.255 | -0.564 | 0.128 |

### Correlation of the day:year strength (raw) with the gain of C over A

|  | correlation | 5% | 95% |
| --- | --- | --- | --- |
| all fits | 0.595 | 0.418 | 0.766 |
| all fits, ranks | 0.172 | 0.028 | 0.328 |
| means of the 11 series | 0.992 | 0.938 | 0.992 |
| means of the 10 New England series | 0.743 | -0.383 | 0.869 |
| GEF14, over origins | 0.346 | 0.035 | 0.677 |
| New England, all fits | 0.078 | -0.070 | 0.210 |
| New England, within series | -0.153 | -0.468 | 0.307 |

### Correlation of the day:year strength (onestep) with the gain of Fa over A

|  | correlation | 5% | 95% |
| --- | --- | --- | --- |
| all fits | 0.674 | 0.507 | 0.834 |
| all fits, ranks | 0.224 | 0.043 | 0.408 |
| means of the 11 series | 0.998 | 0.976 | 0.999 |
| means of the 10 New England series | 0.892 | -0.321 | 0.967 |
| GEF14, over origins | 0.404 | -0.042 | 0.737 |
| New England, all fits | 0.103 | -0.058 | 0.252 |
| New England, within series | -0.059 | -0.477 | 0.301 |

### Correlation of the day:year strength (onestep) with the gain of C over A

|  | correlation | 5% | 95% |
| --- | --- | --- | --- |
| all fits | 0.602 | 0.421 | 0.778 |
| all fits, ranks | 0.203 | 0.028 | 0.369 |
| means of the 11 series | 0.993 | 0.926 | 0.995 |
| means of the 10 New England series | 0.766 | -0.402 | 0.910 |
| GEF14, over origins | 0.423 | -0.007 | 0.743 |
| New England, all fits | 0.090 | -0.070 | 0.235 |
| New England, within series | -0.083 | -0.517 | 0.439 |

### Correlation of the day:year strength (ma) with the gain of Fa over A

|  | correlation | 5% | 95% |
| --- | --- | --- | --- |
| all fits | 0.662 | 0.495 | 0.825 |
| all fits, ranks | 0.183 | 0.013 | 0.362 |
| means of the 11 series | 0.997 | 0.978 | 0.999 |
| means of the 10 New England series | 0.826 | -0.436 | 0.969 |
| GEF14, over origins | 0.036 | -0.452 | 0.445 |
| New England, all fits | 0.065 | -0.086 | 0.210 |
| New England, within series | -0.282 | -0.642 | 0.183 |

### Correlation of the day:year strength (ma) with the gain of C over A

|  | correlation | 5% | 95% |
| --- | --- | --- | --- |
| all fits | 0.593 | 0.413 | 0.765 |
| all fits, ranks | 0.166 | 0.002 | 0.329 |
| means of the 11 series | 0.995 | 0.936 | 0.994 |
| means of the 10 New England series | 0.778 | -0.365 | 0.904 |
| GEF14, over origins | 0.058 | -0.437 | 0.471 |
| New England, all fits | 0.067 | -0.083 | 0.203 |
| New England, within series | -0.281 | -0.635 | 0.325 |

### day:year strength and gain per series

|  | strength, raw | strength, onestep | strength, ma | gain of Fa | s.e. | gain of C | Fa better |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 0.1914 | 0.0903 | 0.4683 | 1.3280 | 0.2608 | 1.3305 | 0.9091 |
| ME | 0.0288 | 0.0059 | 0.0386 | 0.1451 | 0.0638 | 0.0795 | 0.8182 |
| NH | 0.0322 | 0.0063 | 0.0499 | 0.1240 | 0.0731 | 0.1366 | 0.6364 |
| VT | 0.0162 | 0.0045 | 0.0277 | 0.1269 | 0.0523 | 0.0815 | 0.7273 |
| CT | 0.0487 | 0.0094 | 0.0873 | 0.2356 | 0.1230 | 0.2382 | 0.7273 |
| RI | 0.0395 | 0.0084 | 0.0727 | 0.2037 | 0.1053 | 0.2066 | 0.6364 |
| SEMASS | 0.0467 | 0.0094 | 0.0843 | 0.2048 | 0.1171 | 0.2007 | 0.6364 |
| WCMASS | 0.0333 | 0.0071 | 0.0617 | 0.1401 | 0.0860 | 0.1257 | 0.6364 |
| NEMASSBOST | 0.0296 | 0.0061 | 0.0553 | 0.1197 | 0.0888 | 0.1755 | 0.6364 |
| MASS | 0.0354 | 0.0072 | 0.0646 | 0.1481 | 0.0976 | 0.0727 | 0.6364 |
| TOTAL | 0.0376 | 0.0073 | 0.0645 | 0.1765 | 0.1031 | 0.1325 | 0.6364 |

### Gain of Fa by quarter of the strength, raw

|  | fits | of which GEF14 | mean gain | median gain | Fa better |
| --- | --- | --- | --- | --- | --- |
| 0.01498 to 0.03027 | 30 | 0 | 0.146 | 0.121 | 0.733 |
| 0.03027 to 0.03539 | 30 | 0 | 0.135 | 0.063 | 0.667 |
| 0.03539 to 0.04538 | 30 | 0 | 0.180 | 0.088 | 0.633 |
| 0.04538 to 0.19805 | 31 | 11 | 0.602 | 0.215 | 0.742 |

### Rules on the strength, raw (thresholds at the deciles; a description, not a choice)

|  | included | included, GEF14 | included, New England | mean RMSSE | less always | s.e. | mean gain where included | mean gain where left out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| never (A) | 0.000 | 0.000 | 0.000 | 1.854 | 0.268 | 0.084 | nan | 0.268 |
| always (Fa) | 1.000 | 1.000 | 1.000 | 1.586 | 0.000 | 0.000 | 0.268 | nan |
| above null 95%, spectrum | 1.000 | 1.000 | 1.000 | 1.586 | 0.000 | 0.000 | 0.268 | nan |
| above null 95%, weeks | 1.000 | 1.000 | 1.000 | 1.586 | 0.000 | 0.000 | 0.268 | nan |
| F-test p < 0.05 | 1.000 | 1.000 | 1.000 | 1.586 | 0.000 | 0.000 | 0.268 | nan |
| strength > 0.02795 | 0.893 | 1.000 | 0.882 | 1.597 | 0.012 | 0.005 | 0.288 | 0.108 |
| strength > 0.02965 | 0.793 | 1.000 | 0.773 | 1.618 | 0.033 | 0.014 | 0.297 | 0.158 |
| strength > 0.03148 | 0.694 | 1.000 | 0.664 | 1.628 | 0.043 | 0.021 | 0.325 | 0.139 |
| strength > 0.03330 | 0.595 | 1.000 | 0.555 | 1.643 | 0.057 | 0.028 | 0.355 | 0.141 |
| strength > 0.03539 | 0.496 | 1.000 | 0.445 | 1.660 | 0.074 | 0.038 | 0.392 | 0.147 |
| strength > 0.03739 | 0.397 | 1.000 | 0.336 | 1.673 | 0.087 | 0.047 | 0.457 | 0.144 |
| strength > 0.04150 | 0.298 | 1.000 | 0.227 | 1.693 | 0.108 | 0.057 | 0.540 | 0.153 |
| strength > 0.04714 | 0.198 | 1.000 | 0.118 | 1.717 | 0.132 | 0.070 | 0.689 | 0.164 |
| strength > 0.05178 | 0.099 | 1.000 | 0.009 | 1.732 | 0.147 | 0.079 | 1.229 | 0.163 |

### Gain of Fa by quarter of the strength, onestep

|  | fits | of which GEF14 | mean gain | median gain | Fa better |
| --- | --- | --- | --- | --- | --- |
| 0.00418 to 0.00621 | 30 | 0 | 0.117 | 0.121 | 0.700 |
| 0.00621 to 0.00730 | 30 | 0 | 0.145 | 0.080 | 0.733 |
| 0.00730 to 0.00911 | 30 | 0 | 0.221 | 0.092 | 0.600 |
| 0.00911 to 0.09461 | 31 | 11 | 0.580 | 0.198 | 0.742 |

### Rules on the strength, onestep (thresholds at the deciles; a description, not a choice)

|  | included | included, GEF14 | included, New England | mean RMSSE | less always | s.e. | mean gain where included | mean gain where left out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| never (A) | 0.000 | 0.000 | 0.000 | 1.854 | 0.268 | 0.084 | nan | 0.268 |
| always (Fa) | 1.000 | 1.000 | 1.000 | 1.586 | 0.000 | 0.000 | 0.268 | nan |
| above null 95%, spectrum | 1.000 | 1.000 | 1.000 | 1.586 | 0.000 | 0.000 | 0.268 | nan |
| above null 95%, weeks | 1.000 | 1.000 | 1.000 | 1.586 | 0.000 | 0.000 | 0.268 | nan |
| F-test p < 0.05 | 1.000 | 1.000 | 1.000 | 1.586 | 0.000 | 0.000 | 0.268 | nan |
| strength > 0.00561 | 0.893 | 1.000 | 0.882 | 1.599 | 0.013 | 0.008 | 0.286 | 0.122 |
| strength > 0.00606 | 0.793 | 1.000 | 0.773 | 1.609 | 0.023 | 0.013 | 0.309 | 0.112 |
| strength > 0.00630 | 0.694 | 1.000 | 0.664 | 1.623 | 0.037 | 0.020 | 0.333 | 0.122 |
| strength > 0.00677 | 0.595 | 1.000 | 0.555 | 1.643 | 0.057 | 0.029 | 0.355 | 0.141 |
| strength > 0.00730 | 0.496 | 1.000 | 0.445 | 1.652 | 0.066 | 0.035 | 0.408 | 0.132 |
| strength > 0.00751 | 0.397 | 1.000 | 0.336 | 1.666 | 0.081 | 0.044 | 0.473 | 0.134 |
| strength > 0.00859 | 0.298 | 1.000 | 0.227 | 1.691 | 0.105 | 0.057 | 0.548 | 0.150 |
| strength > 0.00937 | 0.198 | 1.000 | 0.118 | 1.711 | 0.126 | 0.067 | 0.719 | 0.157 |
| strength > 0.00989 | 0.099 | 1.000 | 0.009 | 1.736 | 0.150 | 0.078 | 1.193 | 0.167 |

### Gain of Fa by quarter of the strength, ma

|  | fits | of which GEF14 | mean gain | median gain | Fa better |
| --- | --- | --- | --- | --- | --- |
| 0.02460 to 0.05111 | 30 | 0 | 0.164 | 0.171 | 0.767 |
| 0.05111 to 0.06441 | 30 | 0 | 0.114 | 0.063 | 0.667 |
| 0.06441 to 0.08175 | 30 | 0 | 0.205 | 0.095 | 0.600 |
| 0.08175 to 0.47258 | 31 | 11 | 0.580 | 0.198 | 0.742 |

### Rules on the strength, ma (thresholds at the deciles; a description, not a choice)

|  | included | included, GEF14 | included, New England | mean RMSSE | less always | s.e. | mean gain where included | mean gain where left out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| never (A) | 0.000 | 0.000 | 0.000 | 1.854 | 0.268 | 0.084 | nan | 0.268 |
| always (Fa) | 1.000 | 1.000 | 1.000 | 1.586 | 0.000 | 0.000 | 0.268 | nan |
| above null 95%, spectrum | 1.000 | 1.000 | 1.000 | 1.586 | 0.000 | 0.000 | 0.268 | nan |
| above null 95%, weeks | 1.000 | 1.000 | 1.000 | 1.586 | 0.000 | 0.000 | 0.268 | nan |
| F-test p < 0.05 | 1.000 | 1.000 | 1.000 | 1.586 | 0.000 | 0.000 | 0.268 | nan |
| strength > 0.03732 | 0.893 | 1.000 | 0.882 | 1.599 | 0.013 | 0.006 | 0.286 | 0.123 |
| strength > 0.04868 | 0.793 | 1.000 | 0.773 | 1.613 | 0.028 | 0.012 | 0.303 | 0.135 |
| strength > 0.05470 | 0.694 | 1.000 | 0.664 | 1.624 | 0.039 | 0.018 | 0.331 | 0.127 |
| strength > 0.06045 | 0.595 | 1.000 | 0.555 | 1.648 | 0.063 | 0.031 | 0.346 | 0.155 |
| strength > 0.06441 | 0.496 | 1.000 | 0.445 | 1.659 | 0.074 | 0.037 | 0.393 | 0.146 |
| strength > 0.06658 | 0.397 | 1.000 | 0.336 | 1.677 | 0.092 | 0.048 | 0.445 | 0.152 |
| strength > 0.07301 | 0.298 | 1.000 | 0.227 | 1.693 | 0.108 | 0.057 | 0.540 | 0.153 |
| strength > 0.08507 | 0.198 | 1.000 | 0.118 | 1.709 | 0.124 | 0.068 | 0.729 | 0.154 |
| strength > 0.09096 | 0.099 | 1.000 | 0.009 | 1.732 | 0.146 | 0.079 | 1.232 | 0.162 |

## Daily data: 11 series x 50 windows

### Adjusted strength, raw: mean over origins (standard deviation)

|  | week:year | week:trend | year:trend |
| --- | --- | --- | --- |
| GEF14 | 0.00000 (0.00000) | 0.00001 (0.00007) | 0.02410 (0.00490) |
| ME | 0.00347 (0.00406) | 0.00004 (0.00016) | 0.03110 (0.00949) |
| NH | 0.00920 (0.01024) | 0.00045 (0.00078) | 0.01186 (0.00553) |
| VT | 0.00781 (0.00480) | 0.00059 (0.00092) | 0.01079 (0.00385) |
| CT | 0.00538 (0.00642) | 0.00025 (0.00066) | 0.01730 (0.00684) |
| RI | 0.00513 (0.00600) | 0.00013 (0.00036) | 0.02002 (0.00737) |
| SEMASS | 0.00756 (0.00870) | 0.00012 (0.00039) | 0.01928 (0.00587) |
| WCMASS | 0.00773 (0.00872) | 0.00020 (0.00052) | 0.01525 (0.00673) |
| NEMASSBOST | 0.01168 (0.01275) | 0.00014 (0.00035) | 0.01284 (0.00453) |
| MASS | 0.00961 (0.01087) | 0.00013 (0.00039) | 0.01549 (0.00538) |
| TOTAL | 0.00789 (0.00901) | 0.00019 (0.00053) | 0.01582 (0.00597) |

### Adjusted strength, onestep: mean over origins (standard deviation)

|  | week:year | week:trend | year:trend |
| --- | --- | --- | --- |
| GEF14 | 0.00246 (0.00266) | 0.00466 (0.00414) | 0.00000 (0.00000) |
| ME | 0.03956 (0.01488) | 0.00114 (0.00167) | 0.00000 (0.00000) |
| NH | 0.04400 (0.01866) | 0.00332 (0.00261) | 0.00000 (0.00000) |
| VT | 0.04202 (0.01128) | 0.00310 (0.00281) | 0.00000 (0.00000) |
| CT | 0.03923 (0.01352) | 0.00140 (0.00223) | 0.00000 (0.00000) |
| RI | 0.03902 (0.01423) | 0.00084 (0.00167) | 0.00000 (0.00000) |
| SEMASS | 0.04984 (0.02352) | 0.00099 (0.00191) | 0.00000 (0.00000) |
| WCMASS | 0.03984 (0.01418) | 0.00133 (0.00180) | 0.00000 (0.00000) |
| NEMASSBOST | 0.05160 (0.02203) | 0.00143 (0.00171) | 0.00000 (0.00000) |
| MASS | 0.04863 (0.02017) | 0.00113 (0.00171) | 0.00000 (0.00000) |
| TOTAL | 0.04574 (0.01752) | 0.00123 (0.00194) | 0.00000 (0.00000) |

### Adjusted strength, ma: mean over origins (standard deviation)

|  | week:year | week:trend | year:trend |
| --- | --- | --- | --- |
| GEF14 | 0.00451 (0.00492) | 0.00193 (0.00258) | 0.00000 (0.00000) |
| ME | 0.04730 (0.01867) | 0.00169 (0.00241) | 0.00000 (0.00000) |
| NH | 0.05573 (0.02669) | 0.00503 (0.00363) | 0.00000 (0.00000) |
| VT | 0.05762 (0.01722) | 0.00540 (0.00469) | 0.00000 (0.00000) |
| CT | 0.05072 (0.02008) | 0.00296 (0.00386) | 0.00000 (0.00000) |
| RI | 0.05081 (0.02063) | 0.00154 (0.00307) | 0.00000 (0.00000) |
| SEMASS | 0.06621 (0.03353) | 0.00196 (0.00343) | 0.00000 (0.00000) |
| WCMASS | 0.05261 (0.02042) | 0.00255 (0.00306) | 0.00000 (0.00000) |
| NEMASSBOST | 0.06634 (0.03180) | 0.00269 (0.00306) | 0.00000 (0.00000) |
| MASS | 0.06310 (0.02890) | 0.00228 (0.00310) | 0.00000 (0.00000) |
| TOTAL | 0.05876 (0.02502) | 0.00242 (0.00340) | 0.00000 (0.00000) |

### Against the null 'spectrum', raw

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, week:year | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0001 |
| GEF14, week:trend | 0.0000 | 0.0000 | 0.0005 | 0.0000 | 1.0000 | 0.0000 | 0.0046 |
| GEF14, year:trend | 0.0241 | 0.0149 | 0.0397 | 0.0000 | 0.2820 | 1.0000 | 0.8876 |
| New England, week:year | 0.0075 | 0.0000 | 0.0004 | 0.5500 | 0.0210 | 0.4400 | 0.0021 |
| New England, week:trend | 0.0002 | 0.0000 | 0.0012 | 0.1000 | 1.0000 | 0.0100 | 0.0133 |
| New England, year:trend | 0.0170 | 0.0112 | 0.0299 | 0.1160 | 0.3110 | 0.9600 | 0.8829 |

### Against the null 'weeks', raw

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, week:year | 0.0000 | 0.0000 | 0.0001 | 0.0000 | 1.0000 | 0.0000 | 0.0011 |
| GEF14, week:trend | 0.0000 | 0.0000 | 0.0020 | 0.0000 | 1.0000 | 0.0000 | 0.0146 |
| GEF14, year:trend | 0.0241 | 0.0083 | 0.0239 | 0.4600 | 0.0720 | 1.0000 | 0.7378 |
| New England, week:year | 0.0075 | 0.0000 | 0.0027 | 0.5020 | 0.0440 | 0.4400 | 0.0127 |
| New England, week:trend | 0.0002 | 0.0000 | 0.0025 | 0.0120 | 1.0000 | 0.0100 | 0.0374 |
| New England, year:trend | 0.0170 | 0.0045 | 0.0138 | 0.6400 | 0.0280 | 0.9600 | 0.6347 |

### Against the null 'spectrum 6', raw

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, week:year | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0001 |
| GEF14, week:trend | 0.0000 | 0.0000 | 0.0002 | 0.0200 | 1.0000 | 0.0000 | 0.0019 |
| GEF14, year:trend | 0.0241 | 0.0116 | 0.0329 | 0.1200 | 0.1400 | 1.0000 | 0.8121 |
| New England, week:year | 0.0075 | 0.0000 | 0.0013 | 0.5100 | 0.0440 | 0.4400 | 0.0080 |
| New England, week:trend | 0.0002 | 0.0000 | 0.0023 | 0.1240 | 1.0000 | 0.0100 | 0.0406 |
| New England, year:trend | 0.0170 | 0.0107 | 0.0296 | 0.1280 | 0.2120 | 0.9600 | 0.8480 |

### Against the null 'spectrum 24', raw

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, week:year | 0.0000 | 0.0000 | 0.0001 | 0.0000 | 1.0000 | 0.0000 | 0.0010 |
| GEF14, week:trend | 0.0000 | 0.0000 | 0.0024 | 0.0000 | 1.0000 | 0.0000 | 0.0208 |
| GEF14, year:trend | 0.0241 | 0.0127 | 0.0344 | 0.0200 | 0.1970 | 1.0000 | 0.8560 |
| New England, week:year | 0.0075 | 0.0000 | 0.0000 | 0.6100 | 0.0060 | 0.4400 | 0.0003 |
| New England, week:trend | 0.0002 | 0.0000 | 0.0008 | 0.1140 | 1.0000 | 0.0100 | 0.0079 |
| New England, year:trend | 0.0170 | 0.0083 | 0.0230 | 0.1900 | 0.1500 | 0.9600 | 0.8279 |

### Against the null 'spectrum', onestep

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, week:year | 0.0025 | 0.0001 | 0.0185 | 0.0000 | 0.3260 | 0.0000 | 0.0386 |
| GEF14, week:trend | 0.0047 | 0.0000 | 0.0087 | 0.1200 | 0.1250 | 0.1200 | 0.0473 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, week:year | 0.0439 | 0.0039 | 0.0197 | 0.9360 | 0.0040 | 1.0000 | 0.1982 |
| New England, week:trend | 0.0016 | 0.0002 | 0.0072 | 0.0440 | 0.4700 | 0.1120 | 0.1061 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

### Against the null 'weeks', onestep

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, week:year | 0.0025 | 0.0034 | 0.0284 | 0.0000 | 0.5400 | 0.0000 | 0.1130 |
| GEF14, week:trend | 0.0047 | 0.0000 | 0.0111 | 0.1200 | 0.2040 | 0.1200 | 0.0768 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, week:year | 0.0439 | 0.0014 | 0.0157 | 1.0000 | 0.0020 | 1.0000 | 0.1028 |
| New England, week:trend | 0.0016 | 0.0000 | 0.0063 | 0.0460 | 0.4040 | 0.1120 | 0.0743 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0009 | 0.0000 | 1.0000 | 0.0000 | 0.0014 |

### Against the null 'spectrum 6', onestep

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, week:year | 0.0025 | 0.0005 | 0.0182 | 0.0000 | 0.3510 | 0.0000 | 0.0435 |
| GEF14, week:trend | 0.0047 | 0.0000 | 0.0090 | 0.1400 | 0.1290 | 0.1200 | 0.0511 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, week:year | 0.0439 | 0.0057 | 0.0233 | 0.7760 | 0.0080 | 1.0000 | 0.2668 |
| New England, week:trend | 0.0016 | 0.0007 | 0.0096 | 0.0820 | 0.5650 | 0.1120 | 0.1616 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

### Against the null 'spectrum 24', onestep

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, week:year | 0.0025 | 0.0007 | 0.0258 | 0.0000 | 0.4450 | 0.0000 | 0.0869 |
| GEF14, week:trend | 0.0047 | 0.0000 | 0.0116 | 0.1000 | 0.1930 | 0.1200 | 0.0850 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, week:year | 0.0439 | 0.0016 | 0.0156 | 1.0000 | 0.0020 | 1.0000 | 0.1126 |
| New England, week:trend | 0.0016 | 0.0000 | 0.0061 | 0.0640 | 0.4080 | 0.1120 | 0.0758 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

### Against the null 'spectrum', ma

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, week:year | 0.0045 | 0.0001 | 0.0254 | 0.0000 | 0.3290 | 0.0000 | 0.0770 |
| GEF14, week:trend | 0.0019 | 0.0000 | 0.0124 | 0.0000 | 0.3490 | 0.0000 | 0.0841 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, week:year | 0.0569 | 0.0068 | 0.0278 | 0.8500 | 0.0080 | 1.0000 | 0.3677 |
| New England, week:trend | 0.0029 | 0.0003 | 0.0100 | 0.0980 | 0.4090 | 0.2920 | 0.1871 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

### Against the null 'weeks', ma

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, week:year | 0.0045 | 0.0030 | 0.0337 | 0.0000 | 0.4890 | 0.0000 | 0.1547 |
| GEF14, week:trend | 0.0019 | 0.0000 | 0.0134 | 0.0000 | 0.4050 | 0.0000 | 0.1030 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, week:year | 0.0569 | 0.0014 | 0.0176 | 1.0000 | 0.0020 | 1.0000 | 0.1507 |
| New England, week:trend | 0.0029 | 0.0000 | 0.0071 | 0.1480 | 0.3190 | 0.2920 | 0.1057 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0001 |

### Against the null 'spectrum 6', ma

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, week:year | 0.0045 | 0.0006 | 0.0273 | 0.0000 | 0.3600 | 0.0000 | 0.0905 |
| GEF14, week:trend | 0.0019 | 0.0000 | 0.0097 | 0.0200 | 0.3900 | 0.0000 | 0.0574 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, week:year | 0.0569 | 0.0100 | 0.0340 | 0.6120 | 0.0210 | 1.0000 | 0.4553 |
| New England, week:trend | 0.0029 | 0.0014 | 0.0148 | 0.1340 | 0.5190 | 0.2920 | 0.2719 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

### Against the null 'spectrum 24', ma

|  | observed | null median | null 95% | above null 95% | median p | F-test p < 0.05 | F-test p < 0.05 under the null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14, week:year | 0.0045 | 0.0035 | 0.0392 | 0.0000 | 0.5060 | 0.0000 | 0.1878 |
| GEF14, week:trend | 0.0019 | 0.0000 | 0.0172 | 0.0000 | 0.4410 | 0.0000 | 0.1440 |
| GEF14, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| New England, week:year | 0.0569 | 0.0030 | 0.0206 | 0.9920 | 0.0020 | 1.0000 | 0.2273 |
| New England, week:trend | 0.0029 | 0.0000 | 0.0080 | 0.1360 | 0.3440 | 0.2920 | 0.1350 |
| New England, year:trend | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

### Size of the test with the spectrum null at 5%: share of surrogates found significant

|  | week:year | week:trend | year:trend |
| --- | --- | --- | --- |
| raw | 0.0273 | 0.0564 | 0.1455 |
| onestep | 0.1073 | 0.0491 | 0.0000 |
| ma | 0.0764 | 0.0691 | 0.0000 |

### week:year by input and orders: mean strength, and lag 1 autocorrelation of the residuals

|  | 3 harmonics | orders of arm C | lag 1 |
| --- | --- | --- | --- |
| raw, GEF14 | 0.0000 | 0.0000 | 0.7236 |
| raw, New England | 0.0075 | 0.0070 | 0.7265 |
| onestep, GEF14 | 0.0025 | 0.0016 | 0.1460 |
| onestep, New England | 0.0439 | 0.0357 | 0.1014 |
| ma, GEF14 | 0.0045 | 0.0014 | 0.3593 |
| ma, New England | 0.0569 | 0.0487 | 0.3342 |
| level, GEF14 | 0.0000 | 0.0000 | nan |
| level, New England | 0.0000 | 0.0000 | nan |

### Correlation of the week:year strength (raw) with the gain of Fa over A

|  | correlation | 5% | 95% |
| --- | --- | --- | --- |
| all fits | -0.106 | -0.301 | 0.086 |
| all fits, ranks | -0.114 | -0.292 | 0.070 |
| means of the 11 series | 0.769 | 0.146 | 0.893 |
| means of the 10 New England series | 0.739 | 0.448 | 0.826 |
| GEF14, over origins | nan | nan | nan |
| New England, all fits | -0.124 | -0.321 | 0.069 |
| New England, within series | -0.150 | -0.358 | 0.057 |

### Correlation of the week:year strength (raw) with the gain of C over A

|  | correlation | 5% | 95% |
| --- | --- | --- | --- |
| all fits | -0.089 | -0.286 | 0.065 |
| all fits, ranks | -0.126 | -0.294 | 0.039 |
| means of the 11 series | 0.695 | 0.019 | 0.786 |
| means of the 10 New England series | 0.399 | 0.068 | 0.569 |
| GEF14, over origins | nan | nan | nan |
| New England, all fits | -0.115 | -0.336 | 0.062 |
| New England, within series | -0.128 | -0.357 | 0.054 |

### Correlation of the week:year strength (onestep) with the gain of Fa over A

|  | correlation | 5% | 95% |
| --- | --- | --- | --- |
| all fits | -0.097 | -0.266 | 0.072 |
| all fits, ranks | -0.134 | -0.299 | 0.046 |
| means of the 11 series | 0.566 | -0.206 | 0.864 |
| means of the 10 New England series | 0.564 | 0.250 | 0.759 |
| GEF14, over origins | 0.073 | -0.177 | 0.314 |
| New England, all fits | -0.155 | -0.345 | 0.038 |
| New England, within series | -0.176 | -0.375 | 0.030 |

### Correlation of the week:year strength (onestep) with the gain of C over A

|  | correlation | 5% | 95% |
| --- | --- | --- | --- |
| all fits | -0.076 | -0.228 | 0.047 |
| all fits, ranks | -0.141 | -0.287 | 0.003 |
| means of the 11 series | 0.720 | -0.195 | 0.895 |
| means of the 10 New England series | 0.269 | -0.053 | 0.459 |
| GEF14, over origins | 0.093 | -0.109 | 0.315 |
| New England, all fits | -0.151 | -0.365 | 0.025 |
| New England, within series | -0.162 | -0.389 | 0.019 |

### Correlation of the week:year strength (ma) with the gain of Fa over A

|  | correlation | 5% | 95% |
| --- | --- | --- | --- |
| all fits | -0.088 | -0.261 | 0.088 |
| all fits, ranks | -0.106 | -0.274 | 0.081 |
| means of the 11 series | 0.635 | -0.117 | 0.899 |
| means of the 10 New England series | 0.731 | 0.463 | 0.845 |
| GEF14, over origins | 0.100 | -0.153 | 0.341 |
| New England, all fits | -0.136 | -0.326 | 0.056 |
| New England, within series | -0.161 | -0.361 | 0.041 |

### Correlation of the week:year strength (ma) with the gain of C over A

|  | correlation | 5% | 95% |
| --- | --- | --- | --- |
| all fits | -0.073 | -0.231 | 0.054 |
| all fits, ranks | -0.102 | -0.248 | 0.042 |
| means of the 11 series | 0.783 | -0.104 | 0.920 |
| means of the 10 New England series | 0.512 | 0.169 | 0.634 |
| GEF14, over origins | 0.094 | -0.097 | 0.297 |
| New England, all fits | -0.138 | -0.352 | 0.040 |
| New England, within series | -0.153 | -0.379 | 0.033 |

### week:year strength and gain per series

|  | strength, raw | strength, onestep | strength, ma | gain of Fa | s.e. | gain of C | Fa better |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GEF14 | 0.0000 | 0.0025 | 0.0045 | 0.0038 | 0.0233 | -0.0143 | 0.5200 |
| ME | 0.0035 | 0.0396 | 0.0473 | -0.0281 | 0.0391 | 0.0015 | 0.5200 |
| NH | 0.0092 | 0.0440 | 0.0557 | 0.0366 | 0.0338 | 0.0398 | 0.5800 |
| VT | 0.0078 | 0.0420 | 0.0576 | 0.0533 | 0.0277 | 0.0893 | 0.6200 |
| CT | 0.0054 | 0.0392 | 0.0507 | 0.0353 | 0.0353 | 0.0557 | 0.6400 |
| RI | 0.0051 | 0.0390 | 0.0508 | 0.0449 | 0.0313 | 0.0624 | 0.6800 |
| SEMASS | 0.0076 | 0.0498 | 0.0662 | 0.0555 | 0.0366 | 0.0705 | 0.6200 |
| WCMASS | 0.0077 | 0.0398 | 0.0526 | 0.0445 | 0.0316 | 0.0530 | 0.6800 |
| NEMASSBOST | 0.0117 | 0.0516 | 0.0663 | 0.0629 | 0.0373 | 0.0549 | 0.5600 |
| MASS | 0.0096 | 0.0486 | 0.0631 | 0.0608 | 0.0359 | 0.0603 | 0.5800 |
| TOTAL | 0.0079 | 0.0457 | 0.0588 | 0.0485 | 0.0357 | 0.0615 | 0.5800 |

### Gain of Fa by quarter of the strength, raw

|  | fits | of which GEF14 | mean gain | median gain | Fa better |
| --- | --- | --- | --- | --- | --- |
| 0.00000 to 0.00045 | 275 | 50 | 0.052 | 0.051 | 0.684 |
| 0.00045 to 0.01351 | 137 | 0 | 0.043 | 0.047 | 0.599 |
| 0.01351 to 0.02809 | 138 | 0 | 0.005 | -0.028 | 0.428 |

### Rules on the strength, raw (thresholds at the deciles; a description, not a choice)

|  | included | included, GEF14 | included, New England | mean RMSSE | less always | s.e. | mean gain where included | mean gain where left out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| never (A) | 0.000 | 0.000 | 0.000 | 1.198 | 0.038 | 0.029 | nan | 0.038 |
| always (Fa) | 1.000 | 1.000 | 1.000 | 1.160 | 0.000 | 0.000 | 0.038 | nan |
| above null 95%, spectrum | 0.500 | 0.000 | 0.550 | 1.186 | 0.026 | 0.012 | 0.024 | 0.052 |
| above null 95%, weeks | 0.456 | 0.000 | 0.502 | 1.192 | 0.032 | 0.015 | 0.013 | 0.059 |
| F-test p < 0.05 | 0.400 | 0.000 | 0.440 | 1.198 | 0.038 | 0.016 | 0.001 | 0.063 |
| strength > 0.00000 | 0.556 | 0.000 | 0.612 | 1.179 | 0.019 | 0.010 | 0.034 | 0.043 |
| strength > 0.00045 | 0.500 | 0.000 | 0.550 | 1.186 | 0.026 | 0.011 | 0.024 | 0.052 |
| strength > 0.00591 | 0.400 | 0.000 | 0.440 | 1.197 | 0.037 | 0.016 | 0.002 | 0.062 |
| strength > 0.01247 | 0.300 | 0.000 | 0.330 | 1.199 | 0.040 | 0.019 | -0.005 | 0.057 |
| strength > 0.01755 | 0.200 | 0.000 | 0.220 | 1.196 | 0.036 | 0.023 | 0.010 | 0.045 |
| strength > 0.02113 | 0.100 | 0.000 | 0.110 | 1.198 | 0.038 | 0.026 | -0.004 | 0.043 |

### Gain of Fa by quarter of the strength, onestep

|  | fits | of which GEF14 | mean gain | median gain | Fa better |
| --- | --- | --- | --- | --- | --- |
| 0.00000 to 0.02756 | 138 | 50 | 0.046 | 0.050 | 0.688 |
| 0.02756 to 0.03158 | 137 | 0 | 0.067 | 0.078 | 0.715 |
| 0.03158 to 0.05666 | 137 | 0 | 0.083 | 0.047 | 0.606 |
| 0.05666 to 0.08093 | 138 | 0 | -0.044 | -0.038 | 0.384 |

### Rules on the strength, onestep (thresholds at the deciles; a description, not a choice)

|  | included | included, GEF14 | included, New England | mean RMSSE | less always | s.e. | mean gain where included | mean gain where left out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| never (A) | 0.000 | 0.000 | 0.000 | 1.198 | 0.038 | 0.029 | nan | 0.038 |
| always (Fa) | 1.000 | 1.000 | 1.000 | 1.160 | 0.000 | 0.000 | 0.038 | nan |
| above null 95%, spectrum | 0.851 | 0.000 | 0.936 | 1.162 | 0.002 | 0.003 | 0.043 | 0.012 |
| above null 95%, weeks | 0.909 | 0.000 | 1.000 | 1.160 | 0.000 | 0.002 | 0.041 | 0.004 |
| F-test p < 0.05 | 0.909 | 0.000 | 1.000 | 1.160 | 0.000 | 0.002 | 0.041 | 0.004 |
| strength > 0.02353 | 0.900 | 0.000 | 0.990 | 1.162 | 0.002 | 0.002 | 0.040 | 0.019 |
| strength > 0.02689 | 0.800 | 0.000 | 0.880 | 1.169 | 0.009 | 0.004 | 0.036 | 0.045 |
| strength > 0.02825 | 0.700 | 0.000 | 0.770 | 1.173 | 0.013 | 0.006 | 0.036 | 0.043 |
| strength > 0.02998 | 0.600 | 0.000 | 0.660 | 1.181 | 0.022 | 0.009 | 0.027 | 0.054 |
| strength > 0.03158 | 0.500 | 0.000 | 0.550 | 1.188 | 0.028 | 0.011 | 0.019 | 0.057 |
| strength > 0.04121 | 0.400 | 0.000 | 0.440 | 1.198 | 0.038 | 0.016 | 0.000 | 0.063 |
| strength > 0.05520 | 0.300 | 0.000 | 0.330 | 1.207 | 0.047 | 0.020 | -0.031 | 0.067 |
| strength > 0.05869 | 0.200 | 0.000 | 0.220 | 1.205 | 0.045 | 0.023 | -0.037 | 0.057 |
| strength > 0.07040 | 0.100 | 0.000 | 0.110 | 1.198 | 0.038 | 0.026 | 0.001 | 0.042 |

### Gain of Fa by quarter of the strength, ma

|  | fits | of which GEF14 | mean gain | median gain | Fa better |
| --- | --- | --- | --- | --- | --- |
| 0.00000 to 0.03356 | 138 | 50 | 0.040 | 0.040 | 0.645 |
| 0.03356 to 0.03870 | 137 | 0 | 0.060 | 0.065 | 0.730 |
| 0.03870 to 0.07646 | 137 | 0 | 0.078 | 0.102 | 0.635 |
| 0.07646 to 0.10941 | 138 | 0 | -0.026 | -0.034 | 0.384 |

### Rules on the strength, ma (thresholds at the deciles; a description, not a choice)

|  | included | included, GEF14 | included, New England | mean RMSSE | less always | s.e. | mean gain where included | mean gain where left out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| never (A) | 0.000 | 0.000 | 0.000 | 1.198 | 0.038 | 0.029 | nan | 0.038 |
| always (Fa) | 1.000 | 1.000 | 1.000 | 1.160 | 0.000 | 0.000 | 0.038 | nan |
| above null 95%, spectrum | 0.773 | 0.000 | 0.850 | 1.167 | 0.007 | 0.004 | 0.040 | 0.031 |
| above null 95%, weeks | 0.909 | 0.000 | 1.000 | 1.160 | 0.000 | 0.002 | 0.041 | 0.004 |
| F-test p < 0.05 | 0.909 | 0.000 | 1.000 | 1.160 | 0.000 | 0.002 | 0.041 | 0.004 |
| strength > 0.02905 | 0.900 | 0.000 | 0.990 | 1.162 | 0.003 | 0.002 | 0.039 | 0.026 |
| strength > 0.03255 | 0.800 | 0.000 | 0.880 | 1.166 | 0.006 | 0.004 | 0.040 | 0.030 |
| strength > 0.03430 | 0.700 | 0.000 | 0.770 | 1.172 | 0.012 | 0.006 | 0.037 | 0.040 |
| strength > 0.03649 | 0.600 | 0.000 | 0.660 | 1.178 | 0.018 | 0.009 | 0.034 | 0.044 |
| strength > 0.03870 | 0.500 | 0.000 | 0.550 | 1.185 | 0.025 | 0.011 | 0.026 | 0.050 |
| strength > 0.05449 | 0.400 | 0.000 | 0.440 | 1.196 | 0.036 | 0.016 | 0.005 | 0.060 |
| strength > 0.07449 | 0.300 | 0.000 | 0.330 | 1.203 | 0.043 | 0.021 | -0.016 | 0.061 |
| strength > 0.07826 | 0.200 | 0.000 | 0.220 | 1.203 | 0.043 | 0.022 | -0.026 | 0.054 |
| strength > 0.09528 | 0.100 | 0.000 | 0.110 | 1.196 | 0.036 | 0.026 | 0.019 | 0.040 |

## Cross-check with stick(), lags 24 and 168, hourly, three origins per series (adjusted strength)

|  | day:week, stick | day:week, shtick, 3 harmonics | day:week, shtick, all harmonics | day:week, shtick with the year | day:trend, stick | day:trend, shtick, 3 harmonics | day:trend, shtick, all harmonics |
| --- | --- | --- | --- | --- | --- | --- | --- |
| raw, GEF14 | 0.0048 | 0.0041 | 0.0048 | 0.0036 | 0.2047 | 0.2110 | 0.2075 |
| raw, ME | 0.0144 | 0.0111 | 0.0128 | 0.0109 | 0.0338 | 0.0323 | 0.0342 |
| raw, NH | 0.0153 | 0.0115 | 0.0126 | 0.0113 | 0.0368 | 0.0370 | 0.0375 |
| raw, VT | 0.0164 | 0.0122 | 0.0139 | 0.0120 | 0.0215 | 0.0216 | 0.0220 |
| raw, CT | 0.0163 | 0.0128 | 0.0136 | 0.0125 | 0.0540 | 0.0550 | 0.0545 |
| raw, RI | 0.0154 | 0.0122 | 0.0127 | 0.0119 | 0.0441 | 0.0448 | 0.0446 |
| raw, SEMASS | 0.0114 | 0.0088 | 0.0094 | 0.0085 | 0.0520 | 0.0530 | 0.0526 |
| raw, WCMASS | 0.0203 | 0.0141 | 0.0149 | 0.0138 | 0.0383 | 0.0393 | 0.0390 |
| raw, NEMASSBOST | 0.0227 | 0.0199 | 0.0204 | 0.0195 | 0.0325 | 0.0344 | 0.0335 |
| raw, MASS | 0.0183 | 0.0146 | 0.0153 | 0.0143 | 0.0395 | 0.0407 | 0.0403 |
| raw, TOTAL | 0.0170 | 0.0134 | 0.0142 | 0.0131 | 0.0422 | 0.0427 | 0.0428 |
| onestep, GEF14 | 0.0166 | 0.0082 | 0.0157 | 0.0081 | 0.1122 | 0.0946 | 0.1122 |
| onestep, ME | 0.0181 | 0.0110 | 0.0142 | 0.0110 | 0.0128 | 0.0060 | 0.0128 |
| onestep, NH | 0.0223 | 0.0164 | 0.0187 | 0.0164 | 0.0115 | 0.0065 | 0.0115 |
| onestep, VT | 0.0245 | 0.0163 | 0.0202 | 0.0163 | 0.0105 | 0.0046 | 0.0105 |
| onestep, CT | 0.0290 | 0.0217 | 0.0239 | 0.0217 | 0.0147 | 0.0099 | 0.0147 |
| onestep, RI | 0.0276 | 0.0213 | 0.0227 | 0.0213 | 0.0144 | 0.0089 | 0.0144 |
| onestep, SEMASS | 0.0207 | 0.0152 | 0.0170 | 0.0152 | 0.0155 | 0.0100 | 0.0156 |
| onestep, WCMASS | 0.0333 | 0.0214 | 0.0237 | 0.0214 | 0.0124 | 0.0077 | 0.0124 |
| onestep, NEMASSBOST | 0.0300 | 0.0243 | 0.0259 | 0.0243 | 0.0100 | 0.0065 | 0.0100 |
| onestep, MASS | 0.0309 | 0.0232 | 0.0250 | 0.0232 | 0.0120 | 0.0076 | 0.0120 |
| onestep, TOTAL | 0.0275 | 0.0204 | 0.0225 | 0.0204 | 0.0124 | 0.0077 | 0.0124 |
