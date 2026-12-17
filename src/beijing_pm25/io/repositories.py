"""Filesystem repositories for raw CSV datasets, Parquet caches, and Joblib bundles."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


class DatasetRepository:
    """Manages loading of raw Beijing PM2.5 hourly observations from disk."""

    def __init__(self, csv_path: Path | str) -> None:
        """Initializes the dataset repository.

        Args:
            csv_path: Path to the raw PRSA CSV dataset.
        """
        self._csv_path = Path(csv_path)

    @property
    def csv_path(self) -> Path:
        """Returns the configured raw CSV path."""
        return self._csv_path

    def load_raw_csv(self) -> pd.DataFrame:
        """Reads the raw CSV file into a pandas DataFrame.

        Returns:
            Raw DataFrame loaded from ``csv_path``.

        Raises:
            FileNotFoundError: If the raw CSV dataset does not exist.
        """
        if not self._csv_path.exists():
            raise FileNotFoundError(f"Raw dataset CSV not found at: {self._csv_path}")
        return pd.read_csv(self._csv_path)


class ArtifactRepository:
    """Manages reading and writing of model bundles, Parquet forecasts, and CSV reports."""

    def __init__(self, artifacts_dir: Path | str) -> None:
        """Initializes the artifact repository without performing disk I/O.

        Args:
            artifacts_dir: Base directory for persisted artifacts.
        """
        self._artifacts_dir = Path(artifacts_dir)

    @property
    def artifacts_dir(self) -> Path:
        """Returns the base artifacts directory."""
        return self._artifacts_dir

    def ensure_dir(self) -> None:
        """Creates the artifacts directory if it does not already exist."""
        self._artifacts_dir.mkdir(parents=True, exist_ok=True)

    def save_parquet(self, frame: pd.DataFrame, path: Path | str) -> Path:
        """Persists a DataFrame to Parquet format.

        Args:
            frame: DataFrame to serialize.
            path: Target Parquet file path.

        Returns:
            Resolved path where the Parquet file was written.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(target)
        return target

    def load_parquet(self, path: Path | str) -> pd.DataFrame:
        """Loads a DataFrame from a Parquet file.

        Args:
            path: Source Parquet file path.

        Returns:
            Deserialized pandas DataFrame.

        Raises:
            FileNotFoundError: If the Parquet file does not exist.
        """
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Parquet artifact not found at: {target}")
        return pd.read_parquet(target)

    def save_csv(self, frame: pd.DataFrame, path: Path | str, index: bool = True) -> Path:
        """Persists a DataFrame to CSV format.

        Args:
            frame: DataFrame to write.
            path: Target CSV file path.
            index: Whether to write the DataFrame index.

        Returns:
            Resolved path where the CSV file was written.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target, index=index)
        return target

    def load_csv(self, path: Path | str, index_col: int | str | None = 0) -> pd.DataFrame:
        """Loads a DataFrame from a CSV report.

        Args:
            path: Source CSV file path.
            index_col: Column to use as row labels.

        Returns:
            Loaded DataFrame.

        Raises:
            FileNotFoundError: If the CSV file does not exist.
        """
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"CSV artifact not found at: {target}")
        return pd.read_csv(target, index_col=index_col)

    def save_bundle(self, bundle: dict[str, Any], path: Path | str) -> Path:
        """Serializes a dictionary model bundle via Joblib.

        Args:
            bundle: Dictionary containing trained pipeline, scalers, and metadata.
            path: Target ``.joblib`` file path.

        Returns:
            Resolved path where the bundle was saved.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, target)
        return target

    def load_bundle(self, path: Path | str) -> dict[str, Any]:
        """Deserializes a Joblib model bundle from disk.

        Args:
            path: Source ``.joblib`` file path.

        Returns:
            Deserialized bundle dictionary.

        Raises:
            FileNotFoundError: If the bundle file does not exist.
            TypeError: If the loaded object is not a dictionary bundle.
        """
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Model bundle not found at: {target}")
        loaded = joblib.load(target)
        if not isinstance(loaded, dict):
            raise TypeError(f"Expected dict model bundle in {target}, got {type(loaded).__name__}.")
        return loaded

    def save_json(self, payload: dict[str, Any], path: Path | str) -> Path:
        """Serializes a dictionary payload to UTF-8 formatted JSON.

        Args:
            payload: JSON-serializable dictionary.
            path: Target ``.json`` file path.

        Returns:
            Resolved path where the JSON file was written.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return target

    def load_json(self, path: Path | str) -> dict[str, Any]:
        """Loads a JSON dictionary from disk.

        Args:
            path: Source ``.json`` file path.

        Returns:
            Parsed dictionary object.

        Raises:
            FileNotFoundError: If the JSON file does not exist.
            TypeError: If the parsed JSON root is not a dictionary.
        """
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"JSON artifact not found at: {target}")
        parsed = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise TypeError(f"Expected JSON object in {target}, got {type(parsed).__name__}.")
        return parsed
