# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
#
# The R methods of the electricity experiment, run on one task file (JSON) written by
# run_experiment.py: one method, one series, one frequency, several origins. For each origin
# the method is fitted on the training window before it and forecasts H steps; the forecast
# and the diagnostics go to the origin's own JSON file (skipped when it exists: resumable).
# When the file task$pause exists, no further origin is started and the exit status is
# task$pause_status.
# Every method gives forecasts of the mean:
# * tbats: smooth::tbats (De Livera et al. 2011 in ADAM's form), lags 1 and the periods,
#   Box-Cox lambda estimated, normal errors, point="mean" (the mean of the back-transformed
#   forecast distribution by Gauss-Hermite quadrature, not the median).
# * dhr: forecast::auto.arima with Fourier terms of each period (regression with ARIMA errors,
#   no seasonal ARIMA terms, no transformation); the number of harmonics K of each period by
#   AICc: a greedy ascent over the ladders below, with the differencing order d fixed at the
#   one auto.arima chose for the first candidate, so that the AICc values are comparable.
# * adam: smooth::adam ETS with several seasonal cycles (lags 1 and the periods), selected by
#   AICc among the pure additive models (model="XXX"), whose point forecasts are means.
# * gam: mgcv::gam, y ~ t + s(cycle, bs="cc", k), the cycle being the hour of the week (hourly)
#   or the day of the week (daily), REML; k tuned by a rolling origin inside the training window
#   (3 origins, H apart, at its end; mean squared error).
# Usage: Rscript methods.R task.json

suppressPackageStartupMessages({
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
task <- fromJSON(args[1], simplifyVector = TRUE)
periods <- task$periods
hourly <- task$freq == "hourly"

LADDER <- list("24" = c(1, 2, 3, 4, 6, 8, 10, 12),
               "168" = c(1, 2, 3, 4, 6, 8, 10, 15, 20, 30),
               "7" = c(1, 2, 3))
GAM_K <- if (hourly) c(12, 24, 48, 72, 96, 144) else c(3, 4, 5, 6, 7)

fourier_terms <- function(t, K) {
  cols <- list()
  for (i in seq_along(periods)) {
    m <- periods[i]
    for (k in seq_len(K[i])) {
      if (2 * k != m) cols[[paste0("s", m, "_", k)]] <- sin(2 * pi * k * t / m)
      cols[[paste0("c", m, "_", k)]] <- cos(2 * pi * k * t / m)
    }
  }
  do.call(cbind, cols)
}

fit_tbats <- function(y, t, H) {
  m <- smooth::tbats(y, lags = c(1, periods), distribution = "dnorm")
  fc <- as.numeric(forecast(m, h = H, interval = "none", point = "mean")$mean)
  list(fc = fc, info = list(model = modelType(m), lambda = m$lambda,
                            harmonics = as.list(m$harmonics), loss = m$lossValue))
}

fit_adam <- function(y, t, H) {
  m <- smooth::adam(y, model = "XXX", lags = c(1, periods))
  fc <- as.numeric(forecast(m, h = H, interval = "none", point = "mean")$mean)
  list(fc = fc, info = list(model = modelType(m), loss = m$lossValue))
}

fit_dhr <- function(y, t, H, t_new) {
  ladders <- lapply(as.character(periods), function(p) LADDER[[p]])
  pos <- rep(1, length(periods))
  K_of <- function(p) mapply(function(l, i) l[i], ladders, p)
  fit_at <- function(p, d = NA) {
    X <- fourier_terms(t, K_of(p))
    f <- if (is.na(d)) forecast::auto.arima(y, xreg = X, seasonal = FALSE)
         else forecast::auto.arima(y, xreg = X, seasonal = FALSE, d = d)
    f
  }
  best <- fit_at(pos)
  d <- forecast::arimaorder(best)[["d"]]
  n_fits <- 1
  repeat {
    cand <- list()
    for (i in seq_along(periods)) if (pos[i] < length(ladders[[i]])) {
      p <- pos; p[i] <- p[i] + 1
      f <- tryCatch(fit_at(p, d), error = function(e) NULL)
      n_fits <- n_fits + 1
      if (!is.null(f)) cand[[length(cand) + 1]] <- list(p = p, f = f)
    }
    if (!length(cand)) break
    a <- sapply(cand, function(x) x$f$aicc)
    if (min(a) >= best$aicc) break
    pos <- cand[[which.min(a)]]$p
    best <- cand[[which.min(a)]]$f
  }
  K <- K_of(pos)
  fc <- as.numeric(forecast::forecast(best, xreg = fourier_terms(t_new, K), h = H)$mean)
  list(fc = fc, info = list(K = as.list(K), order = as.list(forecast::arimaorder(best)),
                            aicc = best$aicc, n_fits = n_fits))
}

cycle_of <- function(t) if (hourly) round(t) %% 168 else round(t) %% 7

gam_fit <- function(y, t, k) {
  d <- data.frame(y = y, t = t, cyc = cycle_of(t))
  mgcv::gam(y ~ t + s(cyc, bs = "cc", k = k), data = d, method = "REML",
            knots = list(cyc = c(0, if (hourly) 168 else 7)))
}

fit_gam <- function(y, t, H, t_new) {
  n <- length(y)
  mse <- sapply(GAM_K, function(k) {
    mean(sapply(3:1, function(i) {
      cut <- n - i * H
      f <- gam_fit(y[1:cut], t[1:cut], k)
      idx <- (cut + 1):(cut + H)
      p <- predict(f, newdata = data.frame(t = t[idx], cyc = cycle_of(t[idx])))
      mean((p - y[idx])^2)
    }))
  })
  k <- GAM_K[which.min(mse)]
  f <- gam_fit(y, t, k)
  fc <- as.numeric(predict(f, newdata = data.frame(t = t_new, cyc = cycle_of(t_new))))
  list(fc = fc, info = list(k = k, tune_mse = as.list(mse), converged = f$converged))
}

if (task$method %in% c("tbats", "adam")) suppressPackageStartupMessages(library(smooth))
if (task$method == "dhr") suppressPackageStartupMessages(library(forecast))

y_all <- task$y
t_all <- task$t
for (j in seq_len(nrow(task$origins))) {
  o <- task$origins[j, ]
  if (file.exists(o$out)) next
  if (file.exists(task$pause)) quit(status = task$pause_status)   # a pause: the rest on resume
  lo <- max(1, o$origin - task$window + 1)
  idx <- lo:o$origin              # o$origin: the last training observation (1-based)
  y <- y_all[idx]; t <- t_all[idx]
  t_new <- t_all[o$origin] + seq_len(o$H)
  warn <- character(0)
  cpu0 <- proc.time()
  res <- tryCatch(withCallingHandlers({
    switch(task$method,
           tbats = fit_tbats(y, t, o$H),
           adam = fit_adam(y, t, o$H),
           dhr = fit_dhr(y, t, o$H, t_new),
           gam = fit_gam(y, t, o$H, t_new))
  }, warning = function(w) {
    warn <<- c(warn, substr(conditionMessage(w), 1, 200))
    invokeRestart("muffleWarning")
  }), error = function(e) list(fc = NULL, error = substr(conditionMessage(e), 1, 300)))
  el <- proc.time() - cpu0
  ok <- !is.null(res$fc) && length(res$fc) == o$H && all(is.finite(res$fc))
  out <- list(method = task$method, series = task$series, freq = task$freq,
              scheme = task$scheme, label = o$label, seed = NA,
              forecast = if (ok) res$fc else NULL, failed = !ok,
              error = if (ok) NULL else if (!is.null(res$error)) res$error else "non-finite or wrong length",
              info = c(res$info, list(warnings = unique(warn))),
              cpu_seconds = unname(el[["user.self"]] + el[["sys.self"]]),
              wall_seconds = unname(el[["elapsed"]]))
  tmp <- paste0(o$out, ".tmp")
  write_json(out, tmp, auto_unbox = TRUE, digits = NA, null = "null")
  file.rename(tmp, o$out)
}
