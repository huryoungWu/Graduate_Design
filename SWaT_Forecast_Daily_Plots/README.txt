SWaT forecasting detectors: daily true-vs-prediction curves
=================================================================

Structure:
    <model>/<date>/<channel>.png       one plot per model/day/channel
    <model>/<date>/day_summary.csv     MAE/RMSE/nMAE/MAPE per channel
    forecast_daily_metrics.csv         all model/day/channel rows
    forecast_model_daily_summary.csv   daily mean MAE/RMSE + median nMAE
    forecast_model_split_summary.csv   same, grouped by train/val/test

Models: TCN, ModernTCN, MICN, LSTM, Transformer, iTransformer (one-step
forecast, seq_len=60, checkpoints from runs/<model>_swat/model.pt).

Curves:
    solid blue  = true value
    dashed orange = one-step prediction (t+1)
    green background = label 0 (normal)
    red background   = label 1 (anomaly)

Notes:
    - Continuous channels are drawn every 5 s; discrete channels keep the
      1 s step, matching plot_swat_daily_channels.py.
    - Predictions are produced for the full series, so days before
      2015-12-28 10:00 are in-sample ("train"); val/test days are
      out-of-sample. The split is shown in each title and CSV.
    - MAE/RMSE are in original sensor units; nMAE divides MAE by the daily
      true range; MAPE is NaN when the true value is all zero.
