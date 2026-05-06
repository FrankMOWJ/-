from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Callable

import pandas as pd
import tushare as ts

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT_DIR / "tushare_data"

DAILY_COLUMNS = [
    "ts_code",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "pre_close",
    "change",
    "pct_chg",
    "vol",
    "amount",
]
DAILY_BASIC_COLUMNS = [
    "ts_code",
    "trade_date",
    "turnover_rate",
    "limit_status",
]
DAILY_OUTPUT_COLUMNS = DAILY_COLUMNS + ["turnover_rate", "limit_status"]
LIMIT_COLUMNS = [
    "ts_code",
    "trade_date",
    "industry",
    "name",
    "close",
    "pct_chg",
    "limit_amount",
    "turnover_ratio",
    "fd_amount",
    "first_time",
    "last_time",
    "open_times",
    "up_stat",
    "limit_times",
    "limit",
]
ST_COLUMNS = [
    "ts_code",
    "name",
    "trade_date",
    "type",
    "type_name",
]


def normalize_date(date_text: str) -> str:
    normalized = date_text.replace("-", "").strip()
    if len(normalized) != 8 or not normalized.isdigit():
        raise ValueError(f"Invalid date: {date_text!r}. Expected YYYYMMDD or YYYY-MM-DD.")
    return normalized


def get_tushare_client(token: str | None) -> ts.pro_api:
    resolved_token = token or os.getenv("TUSHARE_TOKEN")
    if not resolved_token:
        raise ValueError("Missing Tushare token. Pass --token or set TUSHARE_TOKEN.")
    return ts.pro_api(resolved_token)


def ensure_columns(frame: pd.DataFrame | None, columns: list[str]) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=columns)

    result = frame.copy()
    for column in columns:
        if column not in result.columns:
            result[column] = pd.NA
    return result[columns]


def normalize_trade_date_column(frame: pd.DataFrame) -> pd.DataFrame:
    if "trade_date" not in frame.columns or frame.empty:
        return frame

    result = frame.copy()
    result["trade_date"] = (
        result["trade_date"]
        .astype(str)
        .str.replace("-", "", regex=False)
        .str.replace(".0", "", regex=False)
        .str.zfill(8)
    )
    return result


def call_with_retry(
    fetcher: Callable[..., pd.DataFrame],
    dataset_name: str,
    log_trade_date: str,
    max_retries: int,
    retry_sleep_seconds: float,
    request_pause_seconds: float,
    **kwargs,
) -> pd.DataFrame:
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            frame = fetcher(**kwargs)
            time.sleep(request_pause_seconds)
            if frame is None:
                return pd.DataFrame()
            return frame
        except Exception as exc:  # pragma: no cover
            last_error = exc
            if attempt < max_retries:
                time.sleep(retry_sleep_seconds)

    raise RuntimeError(
        f"Failed to fetch {dataset_name} for trade_date={log_trade_date} after {max_retries} attempts."
    ) from last_error


def get_open_trade_dates(pro: ts.pro_api, start_date: str, end_date: str) -> list[str]:
    trade_cal = pro.trade_cal(
        exchange="SSE",
        is_open="1",
        start_date=start_date,
        end_date=end_date,
        fields="cal_date",
    )
    if trade_cal.empty:
        return []
    return trade_cal["cal_date"].astype(str).sort_values().tolist()


def iter_trade_dates(trade_dates: list[str]):
    if tqdm is None:
        return trade_dates
    return tqdm(trade_dates, desc="Downloading tushare data", unit="day")


def fetch_daily_bundle_for_date(
    pro: ts.pro_api,
    trade_date: str,
    max_retries: int,
    retry_sleep_seconds: float,
    request_pause_seconds: float,
) -> pd.DataFrame:
    daily_frame = call_with_retry(
        pro.daily,
        dataset_name="daily",
        log_trade_date=trade_date,
        max_retries=max_retries,
        retry_sleep_seconds=retry_sleep_seconds,
        request_pause_seconds=request_pause_seconds,
        trade_date=trade_date,
        fields=",".join(DAILY_COLUMNS),
    )
    daily_basic_frame = call_with_retry(
        pro.daily_basic,
        dataset_name="daily_basic",
        log_trade_date=trade_date,
        max_retries=max_retries,
        retry_sleep_seconds=retry_sleep_seconds,
        request_pause_seconds=request_pause_seconds,
        trade_date=trade_date,
        fields=",".join(DAILY_BASIC_COLUMNS),
    )

    daily_frame = ensure_columns(daily_frame, DAILY_COLUMNS)
    daily_basic_frame = ensure_columns(daily_basic_frame, DAILY_BASIC_COLUMNS)

    merged = daily_frame.merge(
        daily_basic_frame,
        on=["ts_code", "trade_date"],
        how="left",
    )
    return ensure_columns(merged, DAILY_OUTPUT_COLUMNS)


def fetch_limit_for_date(
    pro: ts.pro_api,
    trade_date: str,
    max_retries: int,
    retry_sleep_seconds: float,
    request_pause_seconds: float,
) -> pd.DataFrame:
    frame = call_with_retry(
        pro.limit_list_d,
        dataset_name="limit_list_d",
        log_trade_date=trade_date,
        max_retries=max_retries,
        retry_sleep_seconds=retry_sleep_seconds,
        request_pause_seconds=request_pause_seconds,
        trade_date=trade_date,
        fields=",".join(LIMIT_COLUMNS),
    )
    return ensure_columns(frame, LIMIT_COLUMNS)


def fetch_st_for_date(
    pro: ts.pro_api,
    trade_date: str,
    max_retries: int,
    retry_sleep_seconds: float,
    request_pause_seconds: float,
) -> pd.DataFrame:
    frame = call_with_retry(
        pro.stock_st,
        dataset_name="stock_st",
        log_trade_date=trade_date,
        max_retries=max_retries,
        retry_sleep_seconds=retry_sleep_seconds,
        request_pause_seconds=request_pause_seconds,
        trade_date=trade_date,
    )
    return ensure_columns(frame, ST_COLUMNS)


def concat_and_sort(frames: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=columns)

    result = pd.concat(frames, ignore_index=True)
    result = ensure_columns(result, columns)
    result = normalize_trade_date_column(result)
    result = result.drop_duplicates().sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
    return result


def get_existing_prefix_files(output_dir: Path, prefix: str) -> list[Path]:
    return sorted(
        path
        for path in output_dir.glob(f"{prefix}_*.fea")
        if path.is_file() and not path.name.startswith(".")
    )


def parse_date_range_from_path(path: Path, prefix: str) -> tuple[str, str] | None:
    stem = path.stem
    prefix_with_sep = f"{prefix}_"
    if not stem.startswith(prefix_with_sep):
        return None

    suffix = stem[len(prefix_with_sep) :]
    parts = suffix.split("_")
    if len(parts) != 2:
        return None

    start_date, end_date = parts
    if not (len(start_date) == 8 and len(end_date) == 8 and start_date.isdigit() and end_date.isdigit()):
        return None
    return start_date, end_date


def resolve_target_date_range(
    existing_files: list[Path],
    prefix: str,
    requested_start: str,
    requested_end: str,
) -> tuple[str, str]:
    target_start = requested_start
    target_end = requested_end

    for existing_path in existing_files:
        date_range = parse_date_range_from_path(existing_path, prefix)
        if date_range is None:
            continue
        file_start, file_end = date_range
        target_start = min(target_start, file_start)
        target_end = max(target_end, file_end)

    return target_start, target_end


def load_existing_cached_data(
    output_dir: Path,
    prefix: str,
    columns: list[str],
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, set[str], list[Path]]:
    existing_files = get_existing_prefix_files(output_dir, prefix)
    cached_frames: list[pd.DataFrame] = []
    cached_trade_dates: set[str] = set()

    for existing_path in existing_files:
        existing_frame = pd.read_feather(existing_path)
        existing_frame = ensure_columns(existing_frame, columns)
        existing_frame = normalize_trade_date_column(existing_frame)
        if "trade_date" in existing_frame.columns:
            existing_frame = existing_frame.loc[
                existing_frame["trade_date"].between(start_date, end_date)
            ].copy()
            cached_trade_dates.update(existing_frame["trade_date"].dropna().astype(str).unique().tolist())
        cached_frames.append(existing_frame)

    return concat_and_sort(cached_frames, columns), cached_trade_dates, existing_files


def save_with_prefix_override(
    frame: pd.DataFrame,
    prefix: str,
    start_date: str,
    end_date: str,
    output_dir: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    final_path = output_dir / f"{prefix}_{start_date}_{end_date}.fea"
    temp_path = output_dir / f".{prefix}_{start_date}_{end_date}.tmp.fea"

    frame.to_feather(temp_path)

    for existing_path in output_dir.glob(f"{prefix}_*.fea"):
        existing_path.unlink()

    temp_path.replace(final_path)
    return final_path


def download_tushare_data(
    start_date: str,
    end_date: str,
    token: str | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    max_retries: int = 3,
    retry_sleep_seconds: float = 1.0,
    request_pause_seconds: float = 0.5,
) -> dict[str, Path]:
    normalized_start = normalize_date(start_date)
    normalized_end = normalize_date(end_date)
    if normalized_start > normalized_end:
        raise ValueError("start_date must be earlier than or equal to end_date.")

    pro = get_tushare_client(token)

    dataset_configs = {
        "daily_data": {
            "prefix": "daily_data",
            "columns": DAILY_OUTPUT_COLUMNS,
            "fetcher": fetch_daily_bundle_for_date,
        },
        "daily_limit_data": {
            "prefix": "daily_limit_data",
            "columns": LIMIT_COLUMNS,
            "fetcher": fetch_limit_for_date,
        },
        "daily_ST_data": {
            "prefix": "daily_ST_data",
            "columns": ST_COLUMNS,
            "fetcher": fetch_st_for_date,
        },
    }

    saved_paths: dict[str, Path] = {}

    for dataset_name, config in dataset_configs.items():
        existing_files = get_existing_prefix_files(output_dir, config["prefix"])
        target_start, target_end = resolve_target_date_range(
            existing_files=existing_files,
            prefix=config["prefix"],
            requested_start=normalized_start,
            requested_end=normalized_end,
        )
        target_trade_dates = get_open_trade_dates(pro, target_start, target_end)
        if not target_trade_dates:
            raise ValueError(
                f"No open trade dates found for dataset={dataset_name} in range {target_start}-{target_end}."
            )

        cached_frame, cached_trade_dates, _ = load_existing_cached_data(
            output_dir=output_dir,
            prefix=config["prefix"],
            columns=config["columns"],
            start_date=target_start,
            end_date=target_end,
        )
        missing_trade_dates = [trade_date for trade_date in target_trade_dates if trade_date not in cached_trade_dates]

        downloaded_frames: list[pd.DataFrame] = []
        for trade_date in iter_trade_dates(missing_trade_dates):
            downloaded_frames.append(
                config["fetcher"](
                    pro=pro,
                    trade_date=trade_date,
                    max_retries=max_retries,
                    retry_sleep_seconds=retry_sleep_seconds,
                    request_pause_seconds=request_pause_seconds,
                )
            )

        merged_frame = concat_and_sort(
            [cached_frame, *downloaded_frames],
            config["columns"],
        )
        saved_paths[dataset_name] = save_with_prefix_override(
            merged_frame,
            prefix=config["prefix"],
            start_date=target_start,
            end_date=target_end,
            output_dir=output_dir,
        )

    return saved_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download daily, limit-up/down, and ST datasets from Tushare for a date range."
    )
    parser.add_argument("--start-date", required=True, help="Start date in YYYYMMDD or YYYY-MM-DD.")
    parser.add_argument("--end-date", required=True, help="End date in YYYYMMDD or YYYY-MM-DD.")
    parser.add_argument(
        "--token", 
        default='d19a552aa2d5cc57dbe2d6535ad38da0bc0a1d8beb47d1f34d60531e', 
        help="Tushare token. Defaults to TUSHARE_TOKEN env var.")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory used to save feather files.",
    )
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum retry count per request.")
    parser.add_argument(
        "--retry-sleep-seconds",
        type=float,
        default=1.0,
        help="Sleep time between retries when a request fails.",
    )
    parser.add_argument(
        "--request-pause-seconds",
        type=float,
        default=0.5,
        help="Sleep time after each Tushare request to reduce rate-limit pressure.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    saved_paths = download_tushare_data(
        start_date=args.start_date,
        end_date=args.end_date,
        token=args.token,
        output_dir=Path(args.output_dir).expanduser().resolve(),
        max_retries=args.max_retries,
        retry_sleep_seconds=args.retry_sleep_seconds,
        request_pause_seconds=args.request_pause_seconds,
    )

    print("Finished downloading Tushare data:")
    for dataset_name, path in saved_paths.items():
        print(f"  - {dataset_name}: {path}")


if __name__ == "__main__":
    main()
