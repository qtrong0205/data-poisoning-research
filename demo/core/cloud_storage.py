
"""
Cloudflare R2 storage integration for the Streamlit demo.

Responsibilities:
- Connect to a private Cloudflare R2 bucket.
- Download class_to_idx.json.
- Download result files while preserving directory structure.
- Download model checkpoints on demand.
- Avoid downloading files that already exist locally.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Iterable
from urllib.parse import urlparse

import importlib
import os
import threading
import boto3
import streamlit as st

from botocore.config import Config
from botocore.exceptions import (
    ClientError,
    BotoCoreError,
)

import demo.config as _demo_config

if not hasattr(_demo_config, "R2_DEFERRED_RESULT_FILENAMES"):
    _demo_config = importlib.reload(_demo_config)

CHECKPOINTS = _demo_config.CHECKPOINTS
CLASS_MAPPING_PATH = _demo_config.CLASS_MAPPING_PATH
CLASS_MAPPING_R2_KEY = _demo_config.CLASS_MAPPING_R2_KEY
RESULTS_DATA_ROOT = _demo_config.RESULTS_DATA_ROOT
RESULTS_R2_PREFIX = _demo_config.RESULTS_R2_PREFIX
RESULTS_ROOTS = _demo_config.RESULTS_ROOTS
R2_DEFERRED_RESULT_FILENAMES = getattr(
    _demo_config,
    "R2_DEFERRED_RESULT_FILENAMES",
    (
        "sample_results.csv",
        "detection_samples_with_class.csv",
        "asr_test_manifest.csv",
        "clean_predictions.csv",
        "asr_predictions.csv",
        "pca_target_class.png",
    ),
)


def _normalize_endpoint_url(
    endpoint_url: Optional[str],
    account_id: Optional[str],
) -> Optional[str]:
    """
    Normalize Cloudflare R2 S3 endpoint URL.

    Strips any bucket path suffix (e.g. '/<bucket_name>') that Cloudflare's
    dashboard includes in the S3 API URL, preventing duplicate bucket segments
    in boto3 path-style requests (which otherwise trigger NoSuchKey).
    """

    raw = (endpoint_url or "").strip()

    if not raw and account_id:
        raw = f"https://{account_id.strip()}.r2.cloudflarestorage.com"

    if not raw:
        return None

    parsed = urlparse(raw)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"

    return raw.rstrip("/")


def _get_r2_config() -> dict:
    """
    Read R2 credentials from Streamlit secrets.

    Local development can also use environment variables.
    """

    try:
        r2_secrets = st.secrets.get("r2", {})
    except Exception:
        r2_secrets = {}

    account_id = r2_secrets.get(
        "account_id",
        os.getenv("R2_ACCOUNT_ID")
    )
    raw_endpoint_url = r2_secrets.get(
        "endpoint_url",
        os.getenv("R2_ENDPOINT_URL")
    )

    config = {
        "account_id": account_id,

        "bucket_name": r2_secrets.get(
            "bucket_name",
            os.getenv("R2_BUCKET_NAME")
        ),

        "access_key_id": r2_secrets.get(
            "access_key_id",
            os.getenv("R2_ACCESS_KEY_ID")
        ),

        "secret_access_key": r2_secrets.get(
            "secret_access_key",
            os.getenv("R2_SECRET_ACCESS_KEY")
        ),

        "endpoint_url": _normalize_endpoint_url(
            raw_endpoint_url,
            account_id,
        ),
    }

    required_keys = (
        "bucket_name",
        "access_key_id",
        "secret_access_key",
        "endpoint_url",
    )

    missing = [
        key
        for key in required_keys
        if not config.get(key)
    ]

    if missing:
        raise RuntimeError(
            "Missing Cloudflare R2 configuration: "
            + ", ".join(missing)
        )

    return config


def is_r2_configured() -> bool:
    """Return whether all required R2 settings are available."""

    try:
        _get_r2_config()
        return True
    except RuntimeError:
        return False


@st.cache_resource
def get_r2_client():
    """
    Create and cache an S3-compatible client for Cloudflare R2.
    """

    config = _get_r2_config()

    client = boto3.client(
        "s3",

        endpoint_url=config["endpoint_url"],

        aws_access_key_id=config["access_key_id"],

        aws_secret_access_key=config["secret_access_key"],

        region_name="auto",

        config=Config(
            signature_version="s3v4",
            retries={
                "max_attempts": 3,
                "mode": "standard",
            },
        ),
    )

    return client


def get_bucket_name() -> str:
    return _get_r2_config()["bucket_name"]


def _safe_destination(
    root: Path,
    relative_path: str,
) -> Path:
    """
    Prevent an object key from escaping the destination directory.
    """

    root = root.resolve()

    destination = (root / relative_path).resolve()

    if destination != root and root not in destination.parents:
        raise ValueError(
            f"Invalid object path: {relative_path}"
        )

    return destination


def _download_object_with_client(
    client,
    bucket: str,
    object_key: str,
    destination: Path,
    force: bool = False,
) -> bool:
    """
    Thread-safe download of one R2 object using a pre-initialized client.
    """

    destination = Path(destination)

    if destination.exists() and not force:
        return False

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = destination.with_name(
        f"{destination.name}.{threading.get_ident()}.tmp"
    )

    try:
        client.download_file(
            bucket,
            object_key,
            str(temp_path),
        )

        # Replace the destination only after successful download.
        temp_path.replace(destination)

        return True

    except (ClientError, BotoCoreError, OSError) as exc:
        if temp_path.exists():
            temp_path.unlink()

        raise RuntimeError(
            f"Failed to download R2 object: {object_key}"
        ) from exc


def _download_object(
    object_key: str,
    destination: Path,
    force: bool = False,
) -> bool:
    """
    Download one R2 object.

    Returns:
        True  - file was downloaded.
        False - existing local file was reused.
    """

    destination = Path(destination)

    if destination.exists() and not force:
        return False

    return _download_object_with_client(
        client=get_r2_client(),
        bucket=get_bucket_name(),
        object_key=object_key,
        destination=destination,
        force=force,
    )


def download_object(
    object_key: str,
    destination: Path,
    force: bool = False,
) -> Path:
    """
    Download a specific object to a local path.
    """

    _download_object(
        object_key=object_key,
        destination=Path(destination),
        force=force,
    )

    return Path(destination)


def ensure_class_mapping(
    force: bool = False,
) -> Path:
    """
    Ensure class_to_idx.json exists locally.
    """

    return download_object(
        object_key=CLASS_MAPPING_R2_KEY,
        destination=CLASS_MAPPING_PATH,
        force=force,
    )


def r2_key_for_result_path(
    local_path: Path,
) -> Optional[str]:
    """
    Convert a local path inside RESULTS_DATA_ROOT to its Cloudflare R2 object key.
    Returns None if local_path is outside RESULTS_DATA_ROOT.
    """

    resolved_target = Path(local_path).resolve()
    resolved_root = Path(RESULTS_DATA_ROOT).resolve()

    try:
        relative_path = resolved_target.relative_to(resolved_root)
    except ValueError:
        return None

    return (
        RESULTS_R2_PREFIX.rstrip("/")
        + "/"
        + relative_path.as_posix()
    )


def result_exists_local_or_r2(
    local_path: Path,
    r2_keys: Optional[set[str]] = None,
) -> bool:
    """
    Check whether a result artifact exists locally or in the listed R2 keys.
    """

    local_path = Path(local_path)
    if local_path.exists():
        return True
    if not r2_keys:
        return False
    object_key = r2_key_for_result_path(local_path)
    return bool(object_key and object_key in r2_keys)


def ensure_result_path(
    result_path: Path,
    force: bool = False,
) -> Path:
    """
    Ensure any result/artifact file inside RESULTS_DATA_ROOT exists locally,
    downloading it on demand from Cloudflare R2 if missing.
    """

    result_path = Path(result_path)

    if result_path.exists() and not force:
        return result_path

    if not is_r2_configured():
        return result_path

    resolved_path = result_path.resolve()
    object_key = r2_key_for_result_path(resolved_path)
    if object_key is None:
        raise ValueError(
            "Result path must be inside RESULTS_DATA_ROOT."
        )

    return download_object(
        object_key=object_key,
        destination=resolved_path,
        force=force,
    )


def ensure_checkpoint_path(
    checkpoint_path: Path,
    force: bool = False,
) -> Path:
    """
    Ensure a checkpoint file inside RESULTS_DATA_ROOT exists locally,
    downloading it on demand from Cloudflare R2 if missing.
    """

    try:
        return ensure_result_path(
            result_path=checkpoint_path,
            force=force,
        )
    except ValueError as exc:
        raise ValueError(
            "Checkpoint path must be inside RESULTS_DATA_ROOT."
        ) from exc


def ensure_checkpoint(
    checkpoint_name: str,
    force: bool = False,
) -> Path:
    """
    Download one model checkpoint on demand.

    checkpoint_name must be a key in config.CHECKPOINTS.
    """

    if checkpoint_name not in CHECKPOINTS:
        raise ValueError(
            f"Unknown checkpoint: {checkpoint_name}. "
            f"Available: {list(CHECKPOINTS.keys())}"
        )

    return ensure_checkpoint_path(
        checkpoint_path=Path(CHECKPOINTS[checkpoint_name]),
        force=force,
    )


@st.cache_data(ttl=600, show_spinner=False)
def list_r2_object_keys(
    object_prefix: str,
) -> set[str]:
    """
    List all object keys under an R2 prefix (cached).
    Returns an empty set if R2 is not configured or unreachable.
    """

    if not is_r2_configured():
        return set()

    prefix = object_prefix.lstrip("/")
    if prefix and not prefix.endswith("/"):
        prefix += "/"

    try:
        client = get_r2_client()
        paginator = client.get_paginator("list_objects_v2")
        keys: set[str] = set()
        for page in paginator.paginate(
            Bucket=get_bucket_name(),
            Prefix=prefix,
        ):
            for obj in page.get("Contents", []):
                key = obj.get("Key", "")
                if key and not key.endswith("/"):
                    keys.add(key)
        return keys
    except (ClientError, BotoCoreError, RuntimeError):
        return set()


def download_prefix(
    object_prefix: str,
    destination_root: Path,
    allowed_extensions: Optional[Iterable[str]] = None,
    excluded_filenames: Optional[Iterable[str]] = None,
    force: bool = False,
    max_workers: int = 8,
) -> int:
    """
    Download all objects under an R2 prefix.

    Args:
        object_prefix:
            R2 prefix to list.
        destination_root:
            Local root directory.
        allowed_extensions:
            Optional extension filter, e.g. (".csv", ".json", ".png").
        excluded_filenames:
            Optional set of base filenames to skip during bulk sync
            (e.g. heavy per-sample dumps loaded on demand via ensure_result_path).
        force:
            Redownload existing files.
        max_workers:
            Number of parallel download threads for missing objects.

    Returns:
        Number of files downloaded.
    """

    client = get_r2_client()
    bucket = get_bucket_name()

    prefix = object_prefix.lstrip("/")

    if not prefix.endswith("/"):
        prefix += "/"

    destination_root = Path(
        destination_root
    ).resolve()

    normalized_extensions = (
        {ext.lower() for ext in allowed_extensions}
        if allowed_extensions is not None
        else None
    )
    excluded_names = (
        {name.lower() for name in excluded_filenames}
        if excluded_filenames is not None
        else set()
    )

    paginator = client.get_paginator(
        "list_objects_v2"
    )

    pending_tasks: list[tuple[str, Path]] = []

    try:
        pages = paginator.paginate(
            Bucket=bucket,
            Prefix=prefix,
        )

        for page in pages:
            for obj in page.get("Contents", []):
                object_key = obj["Key"]

                # Ignore directory placeholders.
                if object_key.endswith("/"):
                    continue

                relative_key = object_key[len(prefix):]

                if not relative_key:
                    continue

                rel_path = Path(relative_key)
                if rel_path.name.lower() in excluded_names:
                    continue

                if normalized_extensions is not None:
                    suffix = rel_path.suffix.lower()
                    if suffix not in normalized_extensions:
                        continue

                destination = _safe_destination(
                    destination_root,
                    relative_key,
                )

                if destination.exists() and not force:
                    continue

                pending_tasks.append((object_key, destination))

        if not pending_tasks:
            return 0

        downloaded_count = 0
        workers = max(1, min(max_workers, len(pending_tasks)))
        if workers == 1:
            for object_key, destination in pending_tasks:
                if _download_object_with_client(
                    client,
                    bucket,
                    object_key,
                    destination,
                    force=force,
                ):
                    downloaded_count += 1
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        _download_object_with_client,
                        client,
                        bucket,
                        object_key,
                        destination,
                        force,
                    )
                    for object_key, destination in pending_tasks
                ]
                for fut in futures:
                    if fut.result():
                        downloaded_count += 1

    except (ClientError, BotoCoreError) as exc:
        raise RuntimeError(
            f"Failed to download R2 prefix: {prefix}"
        ) from exc

    return downloaded_count


def sync_results(
    force: bool = False,
) -> int:
    """
    Download analysis/result files required by the demo.

    Checkpoints and heavy per-sample dumps (R2_DEFERRED_RESULT_FILENAMES)
    are intentionally excluded from startup bulk sync and downloaded on demand
    via ensure_checkpoint() / ensure_result_path().
    """

    downloaded_count = 0

    extensions = (
        ".csv",
        ".json",
        ".yaml",
        ".yml",
        ".png",
        ".jpg",
        ".jpeg",
        ".parquet",
    )

    for local_root in RESULTS_ROOTS:

        local_root = Path(local_root).resolve()

        try:
            relative_path = local_root.relative_to(
                RESULTS_DATA_ROOT
            )
        except ValueError:
            # Ignore custom paths outside RESULTS_DATA_ROOT.
            continue

        object_prefix = (
            RESULTS_R2_PREFIX.rstrip("/")
            + "/"
            + relative_path.as_posix().rstrip("/")
            + "/"
        )

        downloaded_count += download_prefix(
            object_prefix=object_prefix,
            destination_root=local_root,
            allowed_extensions=extensions,
            excluded_filenames=R2_DEFERRED_RESULT_FILENAMES,
            force=force,
        )

    return downloaded_count

def initialize_cloud_data(
    force: bool = False,
) -> dict:
    """
    Initialize the data required by the Streamlit application.

    Downloads:
    - class_to_idx.json
    - result CSV/JSON/image files

    Does not download model checkpoints.
    """

    if not is_r2_configured():
        raise RuntimeError(
            "Cloudflare R2 is not configured. "
            "Please configure the [r2] section in Streamlit secrets."
        )

    mapping_path = ensure_class_mapping(
        force=force
    )

    downloaded_results = sync_results(
        force=force
    )

    return {
        "class_mapping_path": str(mapping_path),
        "downloaded_results": downloaded_results,
    }


@st.cache_resource(show_spinner="Đang đồng bộ dữ liệu kết quả từ Cloudflare R2...")
def load_cloud_data() -> dict:
    """
    Cached initializer for Streamlit Community Cloud & local runs.

    - When R2 credentials are configured, downloads missing class mapping
      and experiment result files from R2 once per container lifecycle.
    - When R2 credentials are not configured, allows running offline if local
      data already exists; otherwise raises a clear configuration error.
    """

    if is_r2_configured():
        return initialize_cloud_data()

    has_local_results = any(Path(root).exists() for root in RESULTS_ROOTS)
    if Path(CLASS_MAPPING_PATH).exists() or has_local_results:
        return {
            "class_mapping_path": str(CLASS_MAPPING_PATH),
            "downloaded_results": 0,
            "mode": "local",
        }

    raise RuntimeError(
        "Cloudflare R2 chưa được cấu hình và không tìm thấy dữ liệu cục bộ. "
        "Vui lòng cấu hình mục [r2] trong Streamlit Secrets."
    )


def ensure_cloud_data_or_stop() -> dict:
    """
    Ensure cloud/local data is initialized on the current Streamlit page,
    or display a friendly error and stop execution.
    """

    try:
        return load_cloud_data()
    except Exception as exc:
        st.error(f"Không thể tải dữ liệu từ Cloudflare R2: {exc}")
        st.stop()
