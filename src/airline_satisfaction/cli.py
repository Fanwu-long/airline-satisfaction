"""Command line interface for training, stacking, and inference."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__
from .config import (
    DEFAULT_FOLDS,
    DEFAULT_SEED,
    default_artifacts_dir,
    default_data_dir,
)
from .data import DataError, download_data, load_competition_data
from .deploy import export_model
from .models import ModelSettings
from .predict import Predictor
from .stack import StackOptions, stack
from .train import TrainOptions, train

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"


def _configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format=LOG_FORMAT,
        datefmt="%H:%M:%S",
    )


def _settings(args: argparse.Namespace) -> ModelSettings:
    return ModelSettings(
        seed=args.seed,
        lgbm_estimators=args.lgbm_estimators,
        xgb_estimators=args.xgb_estimators,
        catboost_iterations=args.catboost_iterations,
        thread_count=args.threads,
    )


def _cmd_data(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir).expanduser().resolve()
    if args.download:
        download_data(data_dir, force=args.force)
    dataset = load_competition_data(data_dir)
    print(
        f"train={dataset.train.shape} test={dataset.test.shape} target_rate={dataset.train.satisfaction.mean():.5f}"
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    models = ["lgbm", "catboost", "xgb"] if args.model == "all" else [args.model]
    options = TrainOptions(
        data_dir=Path(args.data_dir),
        artifacts_dir=Path(args.artifacts),
        models=models,
        seed=args.seed,
        n_splits=args.folds,
        with_original=not args.no_original,
        extended=args.extended,
        max_rows=args.max_rows,
        teacher_estimators=args.teacher_estimators,
        bootstrap=args.bootstrap,
        settings=_settings(args),
        save_models=not args.no_save_models,
    )
    if args.smoke:
        options.max_rows = options.max_rows or 20_000
        options.n_splits = min(options.n_splits, 2)
        options.settings.lgbm_estimators = min(options.settings.lgbm_estimators, 80)
        options.settings.xgb_estimators = min(options.settings.xgb_estimators, 80)
        options.settings.catboost_iterations = min(options.settings.catboost_iterations, 80)
        options.teacher_estimators = min(options.teacher_estimators, 80)
        options.bootstrap = 0
    results = train(options)
    for name, metrics in results.items():
        print(f"{name:10s} OOF AUC = {metrics['auc']:.6f}  logloss = {metrics['log_loss']:.6f}")
    return 0


def _cmd_stack(args: argparse.Namespace) -> int:
    metrics = stack(
        StackOptions(
            data_dir=Path(args.data_dir),
            artifacts_dir=Path(args.artifacts),
            external_oof_dir=Path(args.external_oof) if args.external_oof else None,
            min_solo_auc=args.min_solo,
            max_correlation=args.max_corr,
            bootstrap=args.bootstrap,
        )
    )
    print(f"stack OOF AUC = {metrics['auc']:.6f}  members={metrics['n_members']}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    bundle = export_model(args.artifacts, args.out, args.model)
    print(f"exported {bundle['model']} to {Path(args.out).resolve()}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    predictor = Predictor(args.model_dir)
    out = predictor.predict_csv(args.input, args.output, threshold=args.threshold)
    print(f"wrote {len(out)} rows to {Path(args.output).resolve()}")
    print(out.head().to_string(index=False))
    return 0


def _cmd_figures(args: argparse.Namespace) -> int:
    from .plots import make_all_figures

    paths = make_all_figures(args.data_dir, args.artifacts, args.out)
    for path in paths:
        print(path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="airline-satisfaction",
        description="Leakage-safe airline satisfaction pipeline (Kaggle Playground S6E10).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    data = sub.add_parser("data", help="validate or download the datasets")
    data.add_argument("--data-dir", default=str(default_data_dir()))
    data.add_argument("--download", action="store_true")
    data.add_argument("--force", action="store_true")
    data.set_defaults(func=_cmd_data)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", default=str(default_data_dir()))
    common.add_argument("--artifacts", default=str(default_artifacts_dir()))
    common.add_argument("--seed", type=int, default=DEFAULT_SEED)
    common.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    common.add_argument("--threads", type=int, default=-1)

    train_p = sub.add_parser("train", parents=[common], help="train one or more models")
    train_p.add_argument("--model", choices=["all", "lgbm", "catboost", "xgb"], default="all")
    train_p.add_argument(
        "--no-original", action="store_true", help="disable external-data features"
    )
    train_p.add_argument("--extended", action="store_true", help="add optional aggregate features")
    train_p.add_argument("--max-rows", type=int, default=None)
    train_p.add_argument("--smoke", action="store_true", help="fast 20k-row, 2-fold smoke run")
    train_p.add_argument("--bootstrap", type=int, default=50)
    train_p.add_argument("--teacher-estimators", type=int, default=800)
    train_p.add_argument("--lgbm-estimators", type=int, default=400)
    train_p.add_argument("--xgb-estimators", type=int, default=600)
    train_p.add_argument("--catboost-iterations", type=int, default=800)
    train_p.add_argument("--no-save-models", action="store_true")
    train_p.set_defaults(func=_cmd_train)

    stack_p = sub.add_parser("stack", parents=[common], help="logistic stack of OOF predictions")
    stack_p.add_argument(
        "--external-oof", default=None, help="optional external OOF library directory"
    )
    stack_p.add_argument("--min-solo", type=float, default=0.950)
    stack_p.add_argument("--max-corr", type=float, default=0.999)
    stack_p.add_argument("--bootstrap", type=int, default=50)
    stack_p.set_defaults(func=_cmd_stack)

    export_p = sub.add_parser("export", help="bundle the best model for inference")
    export_p.add_argument("--artifacts", default=str(default_artifacts_dir()))
    export_p.add_argument("--out", default=str(default_artifacts_dir() / "model"))
    export_p.add_argument("--model", choices=["lgbm", "catboost", "xgb"], default=None)
    export_p.set_defaults(func=_cmd_export)

    predict_p = sub.add_parser("predict", help="score a CSV of passengers")
    predict_p.add_argument("--input", required=True)
    predict_p.add_argument("--output", required=True)
    predict_p.add_argument("--model-dir", default=str(default_artifacts_dir() / "model"))
    predict_p.add_argument("--threshold", type=float, default=0.5)
    predict_p.set_defaults(func=_cmd_predict)

    fig_p = sub.add_parser("figures", help="regenerate EDA and model figures")
    fig_p.add_argument("--data-dir", default=str(default_data_dir()))
    fig_p.add_argument("--artifacts", default=str(default_artifacts_dir()))
    fig_p.add_argument("--out", default="reports/figures")
    fig_p.set_defaults(func=_cmd_figures)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    try:
        return args.func(args)
    except (DataError, FileNotFoundError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
