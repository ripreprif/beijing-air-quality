"""Installable CLI entrypoint (`beijing-pm25`) for training, inspection, and inference."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from beijing_pm25.application.inference_service import EarlyWarningInferenceService
from beijing_pm25.application.training_pipeline import TrainingOrchestrator
from beijing_pm25.config import DEFAULT_CONFIG_PATH, load_config


def build_parser() -> argparse.ArgumentParser:
    """Builds the command-line argument parser for ``beijing-pm25``.

    Returns:
        Configured ``argparse.ArgumentParser``.
    """
    parser = argparse.ArgumentParser(
        prog="beijing-pm25",
        description="Beijing PM2.5 Time-Series Forecasting & Early Warning CLI (CRISP-DM x MLOps).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration file (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="OmegaConf dotlist override (e.g. --set models.ridge.alpha=1.0). Can be repeated.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train", help="Run leakage-free training and refresh artifacts.")
    train_p.add_argument(
        "--skip-timesfm",
        action="store_true",
        help="Train and evaluate only scikit-learn pipelines + baselines.",
    )
    train_p.add_argument(
        "--horizon",
        type=int,
        choices=[1, 6],
        default=1,
        help="Forecast horizon in hours: 1 (default 1-step) or 6 (multi-horizon t..t+5).",
    )

    subparsers.add_parser("leaderboard", help="Display the persisted 2014 Test leaderboard.")

    inspect_p = subparsers.add_parser("inspect", help="Evaluate models on a custom 2014 date range.")
    inspect_p.add_argument("--start", required=True, help="Inclusive start date in 2014 (e.g. 2014-10-07).")
    inspect_p.add_argument("--end", required=True, help="Inclusive end date in 2014 (e.g. 2014-10-12).")

    predict_p = subparsers.add_parser("predict", help="Simulate 1-hour-ahead early warning at a 2014 timestamp.")
    predict_p.add_argument(
        "--timestamp",
        default="2014-02-25 00:00:00",
        help="Target timestamp in 2014 (default: '2014-02-25 00:00:00').",
    )

    export_p = subparsers.add_parser("export-clean", help="Export full leakage-free cleaned dataset to CSV.")
    export_p.add_argument(
        "--output",
        default=None,
        help="Optional output CSV path (defaults to paths.cleaned_data_csv in config.yaml).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Executes the ``beijing-pm25`` CLI command.

    Args:
        argv: Optional list of CLI arguments (used for programmatic testing).

    Returns:
        Process exit status code (``0`` on success).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(config_path=args.config, cli_overrides=list(args.overrides))

    if args.command == "train":
        orchestrator = TrainingOrchestrator(cfg)
        if int(args.horizon) > 1:
            board = orchestrator.run_multi_horizon(
                horizon=int(args.horizon),
                include_timesfm=not bool(args.skip_timesfm),
            )
            print(f"=== MULTI-HORIZON (H={args.horizon}) TEST 2014 AGGREGATE LEADERBOARD ===")
        else:
            board = orchestrator.run(include_timesfm=not bool(args.skip_timesfm))
            print("=== FINAL TEST 2014 LEADERBOARD ===")
        print(board.to_string())
        return 0

    service = EarlyWarningInferenceService(cfg)

    if args.command == "leaderboard":
        board = service.load_leaderboard()
        print("=== FINAL TEST 2014 LEADERBOARD (8,661 GENUINE SENSOR HOURS) ===")
        print(board.to_string())
        return 0

    if args.command == "inspect":
        result = service.inspect_test_date_range(args.start, args.end)
        diag = result.diagnosis
        print(f"=== DIAGNOSIS RENTANG UJI: {diag.start_ts} s.d. {diag.end_ts} ({diag.observed_hours:,} jam asli) ===")
        print(f"- Karakter Polusi : {diag.explanation}")
        print(f"- Pemenang MAE    : {diag.mae_winner}")
        print(f"- Pemenang RMSE   : {diag.rmse_winner}\n")
        print(result.leaderboard.to_string())
        return 0

    if args.command == "predict":
        pred = service.predict_at_test_timestamp(args.timestamp)
        print("=== SIMULASI PERINGATAN DINI PM2.5 BEIJING (1 JAM KE DEPAN) ===")
        print(f"- Waktu Target          : {pred.timestamp}")
        print(f"- Model Digunakan       : {pred.model_used}")
        print(f"- Prediksi PM2.5        : {pred.predicted_pm25_ugm3:.2f} µg/m3")
        if pred.actual_pm25_ugm3 is not None:
            print(f"- Aktual Sensor Asli    : {pred.actual_pm25_ugm3:.2f} µg/m3")
        print(f"- Kategori EPA          : {pred.epa_category}")
        print(f"- Terbitkan Alarm Umum? : {'YA (BAHAYA > 150)' if pred.issue_public_warning else 'TIDAK (AMAN)'}")
        return 0

    if args.command == "export-clean":
        cleaned_df, saved_path = service.export_cleaned_dataset_csv(output_path=args.output)
        print("=== DATASET BERSIH BERHASIL DIEKSPOR KE CSV ===")
        print(f"- Lokasi File     : {saved_path}")
        print(f"- Dimensi Data    : {cleaned_df.shape[0]:,} baris x {cleaned_df.shape[1]} kolom (+ index datetime)")
        print(f"- Rentang Waktu   : {cleaned_df.index.min()} s.d. {cleaned_df.index.max()}")
        print(f"- Total Nilai NaN : {int(cleaned_df.isna().sum().sum())}")
        print(f"- Sebaran Split   : {cleaned_df['split'].value_counts().to_dict()}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
