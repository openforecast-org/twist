# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
#
# Converts the raw sources that Python cannot read to CSV:
# * tsibbledata::vic_elec (half-hourly, 2012-2014) -> data/raw/vic_elec/vic_elec_halfhourly.csv,
#   on a fixed clock of UTC+11 (Australian Eastern Daylight Time all year): the series is
#   regular in absolute time, and on that clock its 52,608 half hours make 1,096 whole days
#   (its local Date has 46 or 50 half hours on the days the clocks change);
# * the ISO New England SMD hourly workbooks (GEFCom2017-D) -> data/raw/isone/smd_<year>.csv,
#   the DEMAND column of the eight load zones.
# Usage: Rscript export_raw.R <data dir>

args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args)) args[1] else "data"

d <- tsibbledata::vic_elec
stopifnot(all(diff(as.numeric(d$Time)) == 1800))
clock <- format(d$Time, "%Y-%m-%d %H:%M", tz = "Etc/GMT-11")
out <- data.frame(time = clock, demand = d$Demand)
stopifnot(all(table(substr(clock, 1, 10)) == 48))
dir.create(file.path(data_dir, "raw", "vic_elec"), showWarnings = FALSE, recursive = TRUE)
write.csv(out, file.path(data_dir, "raw", "vic_elec", "vic_elec_halfhourly.csv"), row.names = FALSE)
writeLines(paste("tsibbledata", as.character(packageVersion("tsibbledata"))),
           file.path(data_dir, "raw", "vic_elec", "VERSION"))

zones <- c("ME", "NH", "VT", "CT", "RI", "SEMASS", "WCMASS", "NEMASSBOST")
smd <- file.path(data_dir, "raw", "gefcom2017", "repo", "inst", "extdata", "smd")
dir.create(file.path(data_dir, "raw", "isone"), showWarnings = FALSE)
for (year in 2013:2016) {
  f <- file.path(smd, sprintf("%d_smd_hourly.xls", year))
  sheets <- readxl::excel_sheets(f)
  res <- NULL
  for (z in zones) {
    x <- readxl::read_excel(f, sheet = z)
    names(x) <- toupper(names(x))
    x <- x[!is.na(x$DEMAND), ]
    res <- rbind(res, data.frame(zone = z, date = format(as.Date(x$DATE)),
                                 hour = as.character(x$HOUR), demand = x$DEMAND))
  }
  write.csv(res, file.path(data_dir, "raw", "isone", sprintf("smd_%d.csv", year)), row.names = FALSE)
}
