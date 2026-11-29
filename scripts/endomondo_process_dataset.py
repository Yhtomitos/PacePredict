"""Build, enrich, and split Endomondo datasets with console progress.

Input: Raw HR/Meta archives or verified reusable pipeline artifacts.
Output: Summary, weather-enriched pool, and training/testing partitions.
Use --summary-only to stop before network retrieval and stratified splitting.
"""

import argparse
import ast
import gzip
import hashlib
import importlib
import json
import math
import re
import shutil
import sqlite3
import tempfile
import time
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from email.message import Message
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "training-data/model-training/processed"
MAX_RECORD_BYTES = 8 * 1024 * 1024
REMOVED_FIELDS = {"calories", "hydration", "weather"}
LITERAL_TOKENS = re.compile(
    r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|\b(?:None|True|False)\b"
)


def status(message: str, **details: Any) -> None:
    """Print an immediately flushed, UTC-timestamped console status.

    Input: Stage description and non-sensitive progress counters.
    Output: A console line suitable for an interactive run or redirected log.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    suffix = " ".join(f"{key}={value}" for key, value in details.items())
    print(
        f"[{stamp}] {message}" + (f" | {suffix}" if suffix else ""), flush=True
    )


def json_literal_token(match: re.Match[str]) -> str:
    """Translate a quoted Python string or constant to its JSON equivalent.

    Input: Lexical token outside other strings; escapes stay within the token.
    Output: JSON token, without evaluating expressions or numeric arrays.
    """
    token = match.group()
    constants = {"None": "null", "True": "true", "False": "false"}
    return (
        constants[token]
        if token in constants
        else json.dumps(ast.literal_eval(token))
    )


def parse_source_record(text: str) -> Any:
    """Parse JSON or Python literals with a fast JSON-compatible path.

    Input: Bounded text containing one source record.
    Output: Parsed literal; unusual Python literals use the original parser.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            return json.loads(LITERAL_TOKENS.sub(json_literal_token, text))
        except (ValueError, SyntaxError):
            return ast.literal_eval(text)


def records(path: Path, *, fast: bool = True) -> Iterator[dict[str, Any]]:
    """Read bounded source records, rejecting malformed input.

    Input: Gzip archive and optional numeric-array parsing acceleration.
    Output: Iterator of dictionaries; malformed input raises ValueError.
    """
    with gzip.open(path, "rb") as stream:
        number = 0
        while line := stream.readline(MAX_RECORD_BYTES + 1):
            number += 1
            if len(line) > MAX_RECORD_BYTES:
                raise ValueError(f"{path.name}:{number}: record too large")
            try:
                text = line.decode("utf-8")
                value = (
                    parse_source_record(text)
                    if fast
                    else ast.literal_eval(text)
                )
            except (SyntaxError, ValueError, UnicodeError) as error:
                raise ValueError(
                    f"{path.name}:{number}: invalid dictionary"
                ) from error
            if not isinstance(value, dict):
                raise ValueError(f"{path.name}:{number}: expected dictionary")
            yield value


def identifier(value: Any) -> int:
    """Validate a source identifier.

    Input: Source identifier value.
    Output: Nonnegative integer, or ValueError.
    """
    if type(value) is not int or value < 0:
        raise ValueError("invalid_identifier")
    return value


def numeric(value: Any, minimum: float | None = None) -> float | None:
    """Normalize optional numeric values without accepting booleans.

    Input: Source value and optional inclusive minimum.
    Output: Finite float or None.
    """
    if type(value) not in (int, float):
        return None
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        return None
    return result


@contextmanager
def gzip_output(path: Path) -> Iterator[gzip.GzipFile]:
    """Write deterministic gzip bytes.

    Input: New staging path.
    Output: Writable binary gzip stream.
    """
    with path.open("xb") as raw:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw,
            mtime=0,
            compresslevel=6,
        ) as stream:
            yield stream


def encoded(value: Any) -> bytes:
    """Serialize strict JSON Lines.

    Input: JSON-compatible value.
    Output: UTF-8 line without NaN or infinity.
    """
    return (
        json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def sha256(path: Path) -> str:
    """Hash a file without reading it all at once.

    Input: File path.
    Output: SHA-256 hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def publish_file(source: Path, destination: Path) -> None:
    """Publish bytes using permissions inherited from the destination folder.

    Input: Private staging file and final destination path.
    Output: Atomically replaced destination; temporary sibling is cleaned up.
    """
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        # Moving from a private Windows temp directory retains its private ACL.
        with source.open("rb") as incoming, temporary.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def joined_record(hr: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """Flatten matching records, giving Meta precedence except for timestamps.

    Input: HR and Meta records for an outdoor workout.
    Output: Flat object with renamed timestamps and unwanted fields removed.
    """
    workout_id = identifier(hr.get("id"))
    user_id = identifier(hr.get("userId"))
    if workout_id != identifier(meta.get("id")):
        raise ValueError("Workout IDs differ")
    if user_id != identifier(meta.get("userId")):
        raise ValueError("User IDs differ")
    if hr.get("sport") != "run" or meta.get("sport") != "run":
        raise ValueError("Expected outdoor running records")
    result = {**hr, **meta}
    for key in REMOVED_FIELDS | {"timestamp"}:
        result.pop(key, None)
    result.update(
        {
            "workout_id": workout_id,
            "user_id": user_id,
            "hr_timestamp": hr.get("timestamp"),
            "workout_timestamp": meta.get("timestamp"),
        }
    )
    return result


FIELDS = (
    "workout_id",
    "user_id",
    "started_at_utc",
    "distance_miles",
    "latitude",
    "longitude",
    "elevation_gain_m",
    "elevation_loss_m",
    "average_heart_rate_bpm",
    "temperature_c",
    "relative_humidity_pct",
    "pace_min_per_mile",
)
KM_PER_MILE = 1.609344
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_VARIABLES = ("temperature_2m", "relative_humidity_2m")
ERA5_DATASET = "reanalysis-era5-single-levels"
ERA5_VARIABLES = ("2m_temperature", "2m_dewpoint_temperature")
CLOUD_ERA5_URL = (
    "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/"
    "full_37-1h-0p25deg-chunk-1.zarr-v3/"
)


def cloud_fetch(key: str) -> bytes:
    """Read one public ERA5 object with bounded memory and backoff.

    Input: Internally generated relative object key on the fixed HTTPS host.
    Output: At most 8 MiB of bytes; no downloaded field is written to disk.
    """
    for attempt in range(5):
        try:
            # The host is fixed; keys are metadata paths or integer indices.
            with urlopen(CLOUD_ERA5_URL + key, timeout=60) as response:  # nosec B310
                payload = response.read(MAX_RECORD_BYTES + 1)
            if len(payload) > MAX_RECORD_BYTES:
                raise ValueError("Cloud object exceeds the 8 MiB limit")
            return payload
        except (HTTPError, URLError) as error:
            if isinstance(error, HTTPError) and error.code not in (
                429,
                500,
                502,
                503,
                504,
            ):
                raise
            if attempt == 4:
                raise
            delay = retry_delay(error, attempt)
            status(
                "Cloud request retry", retry=attempt + 1, wait_seconds=delay
            )
            time.sleep(delay)
    raise RuntimeError("Cloud request retry limit exceeded")


def cloud_modules() -> tuple[Any, Any]:
    """Load the optional scalar-extraction dependencies on demand.

    Input: Installed NumPy and numcodecs packages.
    Output: Modules or actionable dependency error.
    """
    try:
        return (
            importlib.import_module("numpy"),
            importlib.import_module("numcodecs"),
        )
    except ImportError as error:
        raise RuntimeError(
            "Install tests/tooling/requirements-cloud-benchmark.txt "
            "using Python 3.11+ for cloud ERA5 processing"
        ) from error


def cloud_validate_layout() -> dict[str, Any]:
    """Check cloud coordinates, epoch, dimensions, units, and compression.

    Input: Small public metadata and coordinate objects, not weather fields.
    Output: Verified metadata for provenance and safe subsequent indexing.
    """
    numpy, codecs = cloud_modules()
    metadata = {}
    for variable in ERA5_VARIABLES:
        meta = json.loads(cloud_fetch(variable + "/.zarray"))
        attrs = json.loads(cloud_fetch(variable + "/.zattrs"))
        if (
            meta["chunks"] != [1, 721, 1440]
            or meta["dtype"] != "<f4"
            or meta["order"] != "C"
            or meta["filters"] is not None
            or meta["compressor"]["id"] != "blosc"
            or attrs["_ARRAY_DIMENSIONS"] != ["time", "latitude", "longitude"]
            or attrs["units"] != "K"
        ):
            raise ValueError("Unsupported cloud ERA5 layout")
        metadata[variable] = {"array": meta, "attributes": attrs}
    for variable, expected in (
        ("latitude", numpy.linspace(90, -90, 721)),
        ("longitude", numpy.arange(1440) / 4),
    ):
        meta = json.loads(cloud_fetch(variable + "/.zarray"))
        values = numpy.frombuffer(
            codecs.Blosc().decode(cloud_fetch(variable + "/0")),
            dtype=meta["dtype"],
        )
        if not numpy.array_equal(values, expected):
            raise ValueError("Unexpected cloud ERA5 coordinate orientation")
    attrs = json.loads(cloud_fetch("time/.zattrs"))
    if attrs["units"] != "hours since 1900-01-01 00:00:00":
        raise ValueError("Unexpected cloud ERA5 time epoch")
    metadata["time"] = attrs
    return metadata


def cloud_point(row: dict[str, Any]) -> tuple[int, int, int] | None:
    """Map a workout to a UTC hour and nearest global grid indices.

    Input: Summary coordinates and start timestamp.
    Output: Unix hour, descending latitude index, cyclic longitude index.
    """
    request = weather_request(row)
    if request is None:
        return None
    params, hour = request
    return (
        hour,
        min(720, max(0, round((90 - params["latitude"]) * 4))),
        round((params["longitude"] % 360) * 4) % 1440,
    )


def cloud_initialize(
    connection: sqlite3.Connection, source: Path, digest: str
) -> None:
    """Bind a resumable scalar cache to one exact workout summary and store.

    Input: Open local database, source archive, and verified source checksum.
    Output: Unique required grid points and atomic progress tables.
    """
    connection.executescript(
        "CREATE TABLE IF NOT EXISTS metadata "
        "(key TEXT PRIMARY KEY, value TEXT);"
        "CREATE TABLE IF NOT EXISTS points (hour INTEGER, lat INTEGER, "
        "lon INTEGER, PRIMARY KEY(hour, lat, lon));"
        "CREATE TABLE IF NOT EXISTS jobs (hour INTEGER, variable TEXT, "
        "sha256 TEXT, bytes INTEGER, retrieved_at TEXT, "
        "PRIMARY KEY(hour, variable));"
        "CREATE TABLE IF NOT EXISTS scalars (hour INTEGER, variable TEXT, "
        "lat INTEGER, lon INTEGER, value REAL, "
        "PRIMARY KEY(hour, variable, lat, lon));"
    )
    binding = encoded({"source_sha256": digest, "store": CLOUD_ERA5_URL})
    existing = connection.execute(
        "SELECT value FROM metadata WHERE key='binding'"
    ).fetchone()
    if existing:
        if existing[0] != binding:
            raise ValueError(
                "Cloud scalar cache belongs to another source/store"
            )
        return
    points = {
        point
        for row in summary_rows(source)
        if (point := cloud_point(row)) is not None
    }
    if not points:
        raise ValueError("No workouts have valid coordinates and time")
    connection.executemany(
        "INSERT INTO points VALUES (?, ?, ?)", sorted(points)
    )
    connection.execute(
        "INSERT INTO metadata VALUES ('binding', ?)", (binding,)
    )
    connection.commit()


def cloud_extract_field(
    connection: sqlite3.Connection, hour: int, variable: str
) -> int:
    """Download one field, retain only required scalars, and release arrays.

    Input: Required hour/variable and transaction-locked scalar database.
    Output: Transferred bytes; scalar values and object provenance in SQLite.
    """
    numpy, codecs = cloud_modules()
    epoch = int(datetime(1900, 1, 1, tzinfo=timezone.utc).timestamp())
    index = (hour - epoch) // 3600
    payload = cloud_fetch(f"{variable}/{index}.0.0")
    raw = codecs.Blosc().decode(payload)
    array = numpy.frombuffer(raw, dtype="<f4").reshape(721, 1440)
    points = connection.execute(
        "SELECT lat, lon FROM points WHERE hour=?", (hour,)
    ).fetchall()
    connection.executemany(
        "INSERT INTO scalars VALUES (?, ?, ?, ?, ?)",
        [
            (hour, variable, lat, lon, numeric(float(array[lat, lon])))
            for lat, lon in points
        ],
    )
    connection.execute(
        "INSERT INTO jobs VALUES (?, ?, ?, ?, ?)",
        (
            hour,
            variable,
            hashlib.sha256(payload).hexdigest(),
            len(payload),
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    return len(payload)


def run_cloud_step_command(parser: argparse.ArgumentParser, args: Any) -> None:
    """Route an explicit single-download invocation without other stages.

    Input: Parsed CLI arguments.
    Output: One completed field extraction or an actionable argument error.
    """
    if (
        args.source
        or args.split_input
        or args.era5_plan_only
        or args.download_era5_only
        or args.replace
        or args.summary_only
    ):
        parser.error("--cloud-step is a separate resumable download mode")
    cloud_step(args.weather_input or args.output, args.era5_cache)


def cloud_step(source: Path, cache: Path) -> dict[str, int]:
    """Perform exactly one weather-field download, then return to the caller.

    Input: Verified summary and persistent compact cache outside raw storage.
    Output: Download counts; rerunning resumes at the next incomplete object.
    """
    report = verified_summary(source)
    if cache.resolve().is_relative_to((PROCESSED.parent / "raw").resolve()):
        raise ValueError("Cloud cache must be outside original raw storage")
    cache.mkdir(parents=True, exist_ok=True)
    with closing(
        sqlite3.connect(cache / "cloud-scalars.sqlite")
    ) as connection:
        cloud_initialize(connection, source, report["output_sha256"])
        # Serialize other step processes to avoid duplicate downloads.
        connection.execute("BEGIN IMMEDIATE")
        layout = connection.execute(
            "SELECT value FROM metadata WHERE key='layout'"
        ).fetchone()
        if layout is None:
            status("Verifying cloud metadata and coordinate layout")
            connection.execute(
                "INSERT INTO metadata VALUES ('layout', ?)",
                (encoded(cloud_validate_layout()),),
            )
        pending = connection.execute(
            "SELECT DISTINCT p.hour, v.variable FROM points p CROSS JOIN "
            "(SELECT ? AS variable UNION ALL SELECT ?) v LEFT JOIN jobs j "
            "ON j.hour=p.hour AND j.variable=v.variable "
            "WHERE j.hour IS NULL ORDER BY p.hour, v.variable DESC LIMIT 1",
            ERA5_VARIABLES,
        ).fetchone()
        transferred = 0
        if pending is not None:
            status("Downloading ONE cloud field", variable=pending[1])
            transferred = cloud_extract_field(connection, *pending)
        if sha256(source) != report["output_sha256"]:
            raise ValueError("Source changed during cloud extraction")
        connection.commit()
        completed = connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[
            0
        ]
        total = (
            2
            * connection.execute(
                "SELECT COUNT(DISTINCT hour) FROM points"
            ).fetchone()[0]
        )
    counts = {
        "completed_fields": completed,
        "total_fields": total,
        "downloaded_bytes": transferred,
    }
    status(
        "PAUSED: one-download step finished; rerun only to continue", **counts
    )
    return counts


def era5_job_key(row: dict[str, Any]) -> tuple[str, int, int] | None:
    """Locate a workout in a 10-degree regional/monthly download group.

    Input: Summary row with start location and time.
    Output: UTC month and grid tiles, or None for missing metadata.
    """
    request = weather_request(row)
    if request is None:
        return None
    params, _ = request
    return (
        params["start_date"][:7],
        min(17, math.floor((params["latitude"] + 90) / 10)),
        min(35, math.floor((params["longitude"] + 180) / 10)),
    )


def plan_era5_downloads(source: Path, cache: Path) -> dict[str, Any]:
    """Plan only occupied regional/monthly ERA5 requests and persist the plan.

    Input: Verified summary and local cache directory outside raw storage.
    Output: JSON plan with dates and estimated value bytes.
    """
    report = verified_summary(source)
    if cache.resolve().is_relative_to((PROCESSED.parent / "raw").resolve()):
        raise ValueError("ERA5 cache must be outside original raw storage")
    grouped: dict[tuple[str, int, int], set[str]] = {}
    skipped = 0
    for row in summary_rows(source):
        key = era5_job_key(row)
        if key is None:
            skipped += 1
            continue
        request = weather_request(row)
        if request is not None:
            grouped.setdefault(key, set()).add(request[0]["start_date"][8:])
    jobs = []
    for (month, lat_tile, lon_tile), days in sorted(grouped.items()):
        south, west = -90 + lat_tile * 10, -180 + lon_tile * 10
        request = {
            "product_type": ["reanalysis"],
            "variable": ERA5_VARIABLES,
            "year": [month[:4]],
            "month": [month[5:]],
            "day": sorted(days),
            "time": [f"{hour:02d}:00" for hour in range(24)],
            "area": [south + 10, west, south, west + 10],
            "data_format": "netcdf",
            "download_format": "unarchived",
        }
        digest = hashlib.sha256(encoded(request)).hexdigest()[:20]
        jobs.append(
            {
                "key": [month, lat_tile, lon_tile],
                "request": request,
                "filename": f"era5-{month}-{digest}.nc",
            }
        )
    plan = {
        "dataset": ERA5_DATASET,
        "source_sha256": report["output_sha256"],
        "workouts": report["matched_workouts"],
        "missing_metadata": skipped,
        "estimated_value_bytes": sum(
            len(job["request"]["day"]) * 24 * 41 * 41 * 2 * 4 for job in jobs
        ),
        "jobs": jobs,
    }
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache, prefix=".combine-") as tmp:
        staging = Path(tmp) / "plan.json"
        staging.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        publish_file(staging, cache / "download-plan.json")
    status(
        "ERA5 download plan ready",
        files=len(jobs),
        estimated_value_gib=round(plan["estimated_value_bytes"] / 1024**3, 2),
        missing_metadata=skipped,
    )
    return plan


def era5_client() -> Any:
    """Create the optional CDS client without logging or requesting secrets.

    Input: Locally configured CDSAPI_KEY or a CDSAPI_RC/.cdsapirc file.
    Output: Authenticated client; actionable setup error if unavailable.
    """
    import os

    config = Path(os.environ.get("CDSAPI_RC", str(Path.home() / ".cdsapirc")))
    if not os.environ.get("CDSAPI_KEY") and not config.is_file():
        raise RuntimeError(
            "Copernicus credentials are not configured. Follow "
            "https://cds.climate.copernicus.eu/how-to-api and manually accept "
            "the reanalysis-era5-single-levels dataset licence. "
            "Configure the token locally; never add it to this repository."
        )
    try:
        module = importlib.import_module("cdsapi")
    except ImportError as error:
        raise RuntimeError(
            "Install tests/tooling/requirements-era5.txt first"
        ) from error
    return module.Client(
        quiet=False, debug=False, retry_max=1, timeout=60, sleep_max=60
    )


def era5_module() -> Any:
    """Load the optional NetCDF decoder only when ERA5 is selected.

    Input: Locally installed optional weather dependencies.
    Output: netCDF4 module, or an actionable installation error.
    """
    try:
        return importlib.import_module("netCDF4")
    except ImportError as error:
        raise RuntimeError(
            "Install tests/tooling/requirements-era5.txt first"
        ) from error


def validate_era5_file(path: Path) -> None:
    """Validate downloaded ERA5 variable names, coordinates, and Kelvin units.

    Input: Downloaded NetCDF file.
    Output: None; malformed or unexpected products raise ValueError.
    """
    with era5_module().Dataset(path) as dataset:
        for name in ("latitude", "longitude", "t2m", "d2m"):
            if name not in dataset.variables:
                raise ValueError(f"ERA5 variable missing: {name}")
        for name in ("latitude", "longitude"):
            if len(dataset.variables[name]) == 0:
                raise ValueError("Empty ERA5 spatial coordinate")
        if not any(
            name in dataset.variables for name in ("valid_time", "time")
        ):
            raise ValueError("ERA5 time coordinate missing")
        for name in ("t2m", "d2m"):
            if getattr(dataset.variables[name], "units", "").lower() not in (
                "k",
                "kelvin",
            ):
                raise ValueError("Expected ERA5 temperature in Kelvin")


def cached_era5_file(job: dict[str, Any], cache: Path) -> bool:
    """Check request identity and compressed/file checksum before cache reuse.

    Input: Planned request and cache directory.
    Output: True only for an intact matching file with a completion manifest.
    """
    target = cache / job["filename"]
    manifest = target.with_suffix(".build.json")
    if not target.exists() or not manifest.exists():
        return False
    report = json.loads(manifest.read_text(encoding="utf-8"))
    expected = json.loads(json.dumps(job["request"]))
    if (
        report.get("request") != expected
        or report.get("dataset") != ERA5_DATASET
    ):
        raise ValueError("Cached ERA5 request does not match download plan")
    if sha256(target) != report.get("sha256"):
        raise ValueError(
            "Cached ERA5 checksum mismatch; remove corrupt file to retry"
        )
    return True


def retrieve_era5_job(client: Any, job: dict[str, Any], cache: Path) -> None:
    """Download and validate one job, with exponential HTTP rate-limit retries.

    Input: CDS client, planned request, and local cache.
    Output: NetCDF and manifest; failures leave no partial file.
    """
    target = cache / job["filename"]
    with tempfile.TemporaryDirectory(dir=cache, prefix=".combine-") as tmp:
        staging = Path(tmp)
        for attempt in range(5):
            try:
                client.retrieve(
                    ERA5_DATASET, job["request"], str(staging / "data.nc")
                )
                break
            except Exception as error:
                response = getattr(error, "response", None)
                code = getattr(response, "status_code", None)
                if code != 429 and (code is None or not 500 <= code < 600):
                    raise
                if attempt == 4:
                    raise
                headers = Message()
                headers["Retry-After"] = str(
                    getattr(response, "headers", {}).get("Retry-After", "")
                )
                delay = retry_delay(
                    HTTPError("", code, str(error), headers, None), attempt
                )
                status(
                    "ERA5 HTTP retry", retry=attempt + 1, wait_seconds=delay
                )
                (staging / "data.nc").unlink(missing_ok=True)
                time.sleep(delay)
        validate_era5_file(staging / "data.nc")
        report = {
            "dataset": ERA5_DATASET,
            "request": job["request"],
            "sha256": sha256(staging / "data.nc"),
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (staging / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        publish_file(staging / "data.nc", target)
        publish_file(
            staging / "report.json", target.with_suffix(".build.json")
        )


def download_era5(plan: dict[str, Any], cache: Path) -> None:
    """Retrieve required regional files, resuming cached jobs.

    Input: Generated request plan and persistent cache directory.
    Output: Required ERA5 NetCDF files and per-file provenance manifests.
    """
    client = None
    jobs = plan["jobs"]
    for index, job in enumerate(jobs, 1):
        if cached_era5_file(job, cache):
            status("ERA5 cached file verified", file=index, total=len(jobs))
            continue
        if client is None:
            client = era5_client()
            era5_module()
        status("ERA5 download queued/downloading", file=index, total=len(jobs))
        retrieve_era5_job(client, job, cache)
        status("ERA5 download complete", file=index, total=len(jobs))


def era5_humidity(
    temperature: float | None, dewpoint: float | None
) -> float | None:
    """Compute relative humidity using the ERA Explorer Magnus approximation.

    Input: Temperature and dew point in Kelvin.
    Output: Humidity percent capped at saturation, or None.
    """
    if (
        temperature is None
        or dewpoint is None
        or temperature <= 0
        or dewpoint <= 0
    ):
        return None
    temp, dew = temperature - 273.15, dewpoint - 273.15
    try:
        result = 100 * math.exp(
            17.625 * dew / (243.04 + dew) - 17.625 * temp / (243.04 + temp)
        )
    except (OverflowError, ZeroDivisionError):
        return None
    value = numeric(result, 0)
    return min(100.0, value) if value is not None else None


def era5_point(
    dataset: Any, row: dict[str, Any]
) -> tuple[float | None, float | None]:
    """Extract nearest-grid values at the exact rounded UTC workout hour.

    Input: Open NetCDF dataset and summary row.
    Output: Celsius and relative humidity; missing values remain None.
    """
    module = era5_module()
    request = weather_request(row)
    if request is None:
        return None, None
    params, hour = request
    latitudes = dataset.variables["latitude"][:]
    longitudes = dataset.variables["longitude"][:]
    lat_index = int(abs(latitudes - params["latitude"]).argmin())
    lon_distances = abs((longitudes - params["longitude"] + 180) % 360 - 180)
    lon_index = int(lon_distances.argmin())
    if (
        abs(float(latitudes[lat_index]) - params["latitude"]) > 0.126
        or float(lon_distances[lon_index]) > 0.126
    ):
        raise ValueError("Workout falls outside cached ERA5 grid")
    time_name = "valid_time" if "valid_time" in dataset.variables else "time"
    timestamp = datetime.fromtimestamp(hour, timezone.utc).replace(tzinfo=None)
    time_index = int(
        module.date2index(
            timestamp, dataset.variables[time_name], select="exact"
        )
    )
    indices = {
        "latitude": lat_index,
        "longitude": lon_index,
        time_name: time_index,
    }
    temperature = era5_scalar(dataset, "t2m", indices)
    dewpoint = era5_scalar(dataset, "d2m", indices)
    return (
        temperature - 273.15 if temperature is not None else None,
        era5_humidity(temperature, dewpoint),
    )


def era5_scalar(
    dataset: Any, name: str, indices: dict[str, int]
) -> float | None:
    """Read one scalar, selecting final ERA5 expver=1 when provided.

    Input: Dataset, variable name, and spatial/time indices.
    Output: Finite scalar or None for a masked/missing value.
    """
    variable = dataset.variables[name]
    selection = []
    for dimension in variable.dimensions:
        if dimension in indices:
            selection.append(indices[dimension])
        elif dimension == "expver":
            versions = list(dataset.variables[dimension][:])
            selection.append(versions.index(1) if 1 in versions else 0)
        elif len(dataset.dimensions[dimension]) == 1:
            selection.append(0)
        else:
            raise ValueError(f"Unexpected ERA5 dimension: {dimension}")
    value = variable[tuple(selection)]
    if bool(getattr(value, "mask", False)):
        return None
    return numeric(float(value))


def enrich_era5(source: Path, output: Path, cache: Path) -> dict[str, Any]:
    """Download required ERA5 blocks and enrich every workout locally.

    Input: Verified summary, new weather output, and persistent ERA5 cache.
    Output: Enriched archive and manifest with direct ERA5 provenance.
    """
    report = verified_summary(source)
    report_path = output.with_suffix(".build.json")
    if (
        output.exists()
        or report_path.exists()
        or output.resolve().is_relative_to(
            (PROCESSED.parent / "raw").resolve()
        )
    ):
        raise ValueError("ERA5 output must be new and outside raw storage")
    plan = plan_era5_downloads(source, cache)
    download_era5(plan, cache)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=".combine-"
    ) as tmp:
        staging = Path(tmp)
        counts = write_era5_rows(source, staging / "data.gz", cache, plan)
        if sha256(source) != plan["source_sha256"]:
            raise ValueError("Source summary changed during ERA5 processing")
        report.update(
            {
                "status": "weather_enriched"
                if counts["missing_weather"] == 0
                else "weather_partial",
                "weather_source_sha256": report["output_sha256"],
                "output_sha256": sha256(staging / "data.gz"),
                "weather_definition": {
                    "provider": "Copernicus ERA5",
                    "dataset": ERA5_DATASET,
                    "matching": "Nearest 0.25-degree grid, nearest UTC hour",
                    "scope": "Start conditions; no elevation downscaling",
                    "humidity": "Magnus 17.625/243.04; capped at 100%",
                    "plan_sha256": sha256(cache / "download-plan.json"),
                    "source_files": [
                        {
                            "filename": job["filename"],
                            "sha256": json.loads(
                                (cache / job["filename"])
                                .with_suffix(".build.json")
                                .read_text()
                            )["sha256"],
                        }
                        for job in plan["jobs"]
                    ],
                    "counts": counts,
                    "attribution": "Copernicus C3S ERA5; CC BY",
                },
            }
        )
        if counts["records"] != report["matched_workouts"]:
            raise ValueError("ERA5 enriched count differs from source")
        (staging / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        publish_file(staging / "data.gz", output)
        publish_file(staging / "report.json", report_path)
    status("ERA5 enrichment published", **counts)
    return report


def write_era5_rows(
    source: Path, output: Path, cache: Path, plan: dict[str, Any]
) -> dict[str, int]:
    """Read each cached tile once and restore the original workout row order.

    Input: Summary, staging path, and complete local download plan/cache.
    Output: Counts and enriched rows; other fields stay unchanged.
    """
    rows = list(summary_rows(source))
    grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = era5_job_key(row)
        if key is not None:
            grouped.setdefault(key, []).append(row)
    for index, job in enumerate(plan["jobs"], 1):
        with era5_module().Dataset(cache / job["filename"]) as dataset:
            for row in grouped[tuple(job["key"])]:
                temperature, humidity = era5_point(dataset, row)
                if row["temperature_c"] is None:
                    row["temperature_c"] = temperature
                if row["relative_humidity_pct"] is None:
                    row["relative_humidity_pct"] = humidity
        status(
            "ERA5 local matching progress",
            files=index,
            total=len(plan["jobs"]),
        )
    missing = 0
    with gzip_output(output) as stream:
        for row in rows:
            missing += (
                row["temperature_c"] is None
                or row["relative_humidity_pct"] is None
            )
            stream.write(encoded(row))
    return {"records": len(rows), "missing_weather": missing}


STRATUM_BOUNDS = {
    "distance_miles": (3.0, 6.0, 13.0, 26.0),
    "elevation_change_m": (50.0, 200.0, 500.0, 1000.0),
    "temperature_c": (0.0, 10.0, 20.0, 30.0),
    "relative_humidity_pct": (40.0, 60.0, 80.0),
}


def workout_stratum(row: dict[str, Any]) -> tuple[int, ...]:
    """Assign joint context bins, using -1 for missing or invalid values.

    Input: Summary row; elevation means ascent plus descent in metres.
    Output: Distance/elevation/temperature/humidity bin indices.
    """
    gain = numeric(row.get("elevation_gain_m"), 0)
    loss = numeric(row.get("elevation_loss_m"), 0)
    values = {
        "distance_miles": numeric(row.get("distance_miles"), 0),
        "elevation_change_m": gain + loss
        if gain is not None and loss is not None
        else None,
        "temperature_c": numeric(row.get("temperature_c")),
        "relative_humidity_pct": numeric(row.get("relative_humidity_pct"), 0),
    }
    if values["distance_miles"] == 0:
        values["distance_miles"] = None
    humidity = values["relative_humidity_pct"]
    if humidity is not None and humidity > 100:
        values["relative_humidity_pct"] = None
    bins = []
    for key, bounds in STRATUM_BOUNDS.items():
        value = values[key]
        bins.append(-1 if value is None else bisect_right(bounds, value))
    return tuple(bins)


def sample_rank(seed: int, value: Any) -> bytes:
    """Produce a stable pseudorandom rank independent of input row order.

    Input: Integer seed and JSON-serializable ID or stratum.
    Output: SHA-256 rank for seeded sampling and allocation tie breaking.
    """
    return hashlib.sha256(encoded([seed, value])).digest()


def allocate_strata(
    groups: dict[tuple[int, ...], list[int]], size: int, seed: int
) -> dict[tuple[int, ...], int]:
    """Allocate an exact proportional holdout using largest remainders.

    Input: Nonempty ID groups, desired count, and allocation seed.
    Output: Per-stratum quotas differing from ideal by less than one record.
    """
    total = sum(map(len, groups.values()))
    if type(size) is not int or not 0 < size < total:
        raise ValueError(
            "Test size must leave nonempty training and test sets"
        )
    quotas = {key: len(ids) * size // total for key, ids in groups.items()}
    ranked = sorted(
        groups,
        key=lambda key: (
            -(len(groups[key]) * size % total),
            sample_rank(seed, key),
        ),
    )
    for key in ranked[: size - sum(quotas.values())]:
        quotas[key] += 1
    return quotas


def summary_rows(source: Path) -> Iterator[dict[str, Any]]:
    """Read bounded current-schema JSON rows for splitting.

    Input: Summary gzip archive.
    Output: Validated row dictionaries; malformed schema or IDs fail.
    """
    with gzip.open(source, "rb") as stream:
        while line := stream.readline(MAX_RECORD_BYTES + 1):
            if len(line) > MAX_RECORD_BYTES:
                raise ValueError("Summary record too large")
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != set(FIELDS):
                raise ValueError("Expected current summary schema")
            identifier(row["workout_id"])
            identifier(row["user_id"])
            yield row


def split_dataset(
    source: Path,
    training: Path,
    testing: Path,
    *,
    test_size: int = 23580,
    seed: int = 42,
    allow_missing_weather: bool = False,
) -> dict[str, Any]:
    """Publish disjoint proportional training/test partitions of a summary.

    Input: Verified summary, new paths, count, seed, and missing-data policy.
    Output: Partition archives and manifests; original stays an unsplit pool.
    """
    status("Stratified split started", testing_records=test_size, seed=seed)
    destinations = (
        training,
        training.with_suffix(".build.json"),
        testing,
        testing.with_suffix(".build.json"),
    )
    paths = (*destinations, source, source.with_suffix(".build.json"))
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("All source and partition paths must differ")
    for path in destinations:
        if path.exists() or path.resolve().is_relative_to(
            (PROCESSED.parent / "raw").resolve()
        ):
            raise ValueError(
                "Partition outputs must be new and outside raw storage"
            )
    report = json.loads(
        source.with_suffix(".build.json").read_text(encoding="utf-8")
    )
    source_hash = sha256(source)
    if (
        report.get("schema_version") != 3
        or source_hash != report["output_sha256"]
    ):
        raise ValueError("Expected verified schema-3 summary")
    groups: dict[tuple[int, ...], list[int]] = {}
    seen: set[int] = set()
    for row in summary_rows(source):
        workout_id = row["workout_id"]
        if workout_id in seen:
            raise ValueError("Duplicate workout ID")
        seen.add(workout_id)
        key = workout_stratum(row)
        if not allow_missing_weather and -1 in key[2:]:
            raise ValueError(
                "Weather missing; enrich first or explicitly allow "
                "missing-weather strata"
            )
        groups.setdefault(key, []).append(workout_id)
    if len(seen) != report["matched_workouts"]:
        raise ValueError("Source count differs from manifest")
    quotas = allocate_strata(groups, test_size, seed)
    status(
        "Strata allocated",
        strata=len(groups),
        training_records=len(seen) - test_size,
        testing_records=test_size,
    )
    selected = {
        workout_id
        for key, ids in groups.items()
        for workout_id in sorted(
            ids, key=lambda value: sample_rank(seed, value)
        )[: quotas[key]]
    }
    split = {
        "seed": seed,
        "test_records": test_size,
        "training_records": len(seen) - test_size,
        "source_sha256": source_hash,
        "method": (
            "Joint fixed bins; proportional largest-remainder allocation; "
            "seeded hash sampling"
        ),
        "bounds": STRATUM_BOUNDS,
        "bins": "Lower-inclusive; -1 denotes missing/invalid",
        "elevation_definition": "elevation_gain_m + elevation_loss_m",
        "allow_missing_weather": allow_missing_weather,
        "strata": [
            {
                "bins": key,
                "source": len(groups[key]),
                "testing": quotas[key],
                "training": len(groups[key]) - quotas[key],
            }
            for key in sorted(groups)
        ],
        "evaluation_scope": (
            "Workout-level random holdout; users may overlap; "
            "not chronological or user-disjoint"
        ),
    }
    publish_partitions(source, training, testing, selected, report, split)
    return split


def publish_partitions(
    source: Path,
    training: Path,
    testing: Path,
    selected: set[int],
    report: dict[str, Any],
    split: dict[str, Any],
) -> None:
    """Stage both complete partitions before publishing any output.

    Input: Source rows, test membership, original manifest, split provenance.
    Output: New archives/manifests with reconciled counts and hashes.
    """
    training.parent.mkdir(parents=True, exist_ok=True)
    testing.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=training.parent, prefix=".combine-"
    ) as tmp:
        staging = Path(tmp)
        counts: Counter[str] = Counter()
        with (
            gzip_output(staging / "training.gz") as train_stream,
            gzip_output(staging / "testing.gz") as test_stream,
        ):
            for row in summary_rows(source):
                label = (
                    "testing" if row["workout_id"] in selected else "training"
                )
                (test_stream if label == "testing" else train_stream).write(
                    encoded(row)
                )
                counts[label] += 1
        if (
            counts["testing"] != split["test_records"]
            or counts["training"] != split["training_records"]
        ):
            raise ValueError("Partition counts differ from allocation")
        if sha256(source) != split["source_sha256"]:
            raise ValueError("Source changed during splitting")
        for label in ("training", "testing"):
            partition_report = {
                **report,
                "matched_workouts": counts[label],
                "output_sha256": sha256(staging / f"{label}.gz"),
                "partition": label,
                "split": split,
            }
            (staging / f"{label}.json").write_text(
                json.dumps(partition_report, indent=2) + "\n", encoding="utf-8"
            )
        for label, destination in (
            ("training", training),
            ("testing", testing),
        ):
            publish_file(staging / f"{label}.gz", destination)
            publish_file(
                staging / f"{label}.json",
                destination.with_suffix(".build.json"),
            )


def weather_request(row: dict[str, Any]) -> tuple[dict[str, Any], int] | None:
    """Map workout metadata to a nearest-hour ERA5 request in UTC.

    Input: Scalar coordinates and timezone-aware workout start.
    Output: Request parameters and target Unix hour, or None if unavailable.
    """
    lat, lon = numeric(row.get("latitude")), numeric(row.get("longitude"))
    if (
        lat is None
        or lon is None
        or not -90 <= lat <= 90
        or not -180 <= lon <= 180
    ):
        return None
    try:
        started = datetime.fromisoformat(
            str(row.get("started_at_utc")).replace("Z", "+00:00")
        )
        if started.utcoffset() is None:
            return None
        hour = (
            started.astimezone(timezone.utc) + timedelta(minutes=30)
        ).replace(minute=0, second=0, microsecond=0)
    except (ValueError, OverflowError):
        return None
    return {
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "start_date": hour.date().isoformat(),
        "end_date": hour.date().isoformat(),
        "hourly": ",".join(WEATHER_VARIABLES),
        "models": "era5",
        "timezone": "GMT",
        "timeformat": "unixtime",
        "temperature_unit": "celsius",
    }, int(hour.timestamp())


def validate_weather(payload: Any) -> dict[str, Any]:
    """Validate API structure and units before caching or using a response.

    Input: Decoded Open-Meteo response.
    Output: Validated response; malformed payloads raise ValueError.
    """
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError("Open-Meteo returned an invalid response")
    hourly, units = payload.get("hourly"), payload.get("hourly_units")
    if not isinstance(hourly, dict) or not isinstance(units, dict):
        raise ValueError("Missing hourly weather data or units")
    if (
        units.get("temperature_2m") != "°C"
        or units.get("relative_humidity_2m") != "%"
    ):
        raise ValueError("Unexpected weather units")
    arrays: list[list[Any]] = []
    for key in ("time", *WEATHER_VARIABLES):
        values = hourly.get(key)
        if not isinstance(values, list):
            raise ValueError("Invalid hourly weather arrays")
        arrays.append(values)
    if len({len(values) for values in arrays}) != 1:
        raise ValueError("Misaligned weather arrays")
    times = arrays[0]
    if any(type(value) is not int for value in times) or len(
        set(times)
    ) != len(times):
        raise ValueError("Invalid or duplicate weather timestamps")
    return payload


def retry_delay(error: Exception, attempt: int) -> float:
    """Honor Retry-After while applying exponential backoff.

    Input: HTTP/network failure and zero-based retry number.
    Output: Delay in seconds; HTTP dates and numeric headers are supported.
    """
    delay = float(2**attempt)
    if isinstance(error, HTTPError) and error.headers:
        header = error.headers.get("Retry-After", "")
        try:
            return max(delay, float(header))
        except ValueError:
            try:
                return max(
                    delay,
                    (
                        parsedate_to_datetime(header)
                        - datetime.now(timezone.utc)
                    ).total_seconds(),
                )
            except (TypeError, ValueError, OverflowError):
                pass
    return delay


class WeatherClient:
    """Fetch historical weather with durable caching and bounded requests."""

    def __init__(
        self, connection: sqlite3.Connection, max_requests: int = 1000
    ):
        """Initialize a cache connection and per-run HTTP attempt budget."""
        if max_requests < 0:
            raise ValueError("Request budget must be nonnegative")
        self.connection = connection
        self.max_requests = max_requests
        self.requests = self.cache_hits = 0
        self.last_request: float | None = None
        connection.execute(
            "CREATE TABLE IF NOT EXISTS weather "
            "(key TEXT PRIMARY KEY, payload TEXT, retrieved_at TEXT)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS weather_attempts (timestamp REAL)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS weather_attempt_time "
            "ON weather_attempts(timestamp)"
        )

    def begin_request(self) -> None:
        """Enforce per-run and rolling-day budgets before each HTTP attempt.

        Input: Client counters and durable request history in this cache.
        Output: Recorded attempt; quota exhaustion raises RuntimeError.
        """
        if self.requests >= self.max_requests:
            raise RuntimeError(
                "Weather request budget reached; rerun with cache"
            )
        recent = self.connection.execute(
            "SELECT count(*) FROM weather_attempts WHERE timestamp > ?",
            (time.time() - 86400,),
        ).fetchone()[0]
        if recent >= 9000:
            raise RuntimeError(
                "Local 24-hour weather limit reached; wait before resuming"
            )
        if self.last_request is not None:
            time.sleep(max(0.0, 1.0 - (time.monotonic() - self.last_request)))
        self.requests += 1
        self.last_request = time.monotonic()
        self.connection.execute(
            "INSERT INTO weather_attempts VALUES (?)", (time.time(),)
        )
        self.connection.commit()
        if self.requests == 1 or self.requests % 25 == 0:
            status(
                "Retrieving weather",
                http_attempts=self.requests,
                budget=self.max_requests,
                cache_hits=self.cache_hits,
            )

    def fetch(self, params: dict[str, Any]) -> dict[str, Any]:
        """Fetch one UTC day, retrying 429/5xx and transient network failures.

        Input: Fixed-endpoint query parameters.
        Output: Validated response; exhausted budgets/errors stop publication.
        """
        for attempt in range(5):
            self.begin_request()
            try:
                # The URL always uses the fixed HTTPS Open-Meteo endpoint.
                with urlopen(  # nosec B310
                    WEATHER_URL + "?" + urlencode(params), timeout=30
                ) as response:
                    data = response.read(2 * 1024 * 1024 + 1)
                if len(data) > 2 * 1024 * 1024:
                    raise ValueError("Weather response too large")
                return validate_weather(json.loads(data))
            except (URLError, TimeoutError) as error:
                if (
                    isinstance(error, HTTPError)
                    and error.code != 429
                    and not 500 <= error.code < 600
                ):
                    raise
                if attempt == 4:
                    raise
                delay = retry_delay(error, attempt)
                status(
                    "Weather request retry",
                    retry=attempt + 1,
                    wait_seconds=round(delay, 1),
                )
                time.sleep(delay)
        raise RuntimeError("Weather retries exhausted")

    def lookup(self, params: dict[str, Any]) -> dict[str, Any]:
        """Reuse a validated cached response or persist a successful fetch.

        Input: Request parameters, also used as the reproducible cache key.
        Output: Hourly response; successful requests are committed immediately.
        """
        key = json.dumps(params, sort_keys=True)
        match = self.connection.execute(
            "SELECT payload FROM weather WHERE key = ?", (key,)
        ).fetchone()
        if match is not None:
            self.cache_hits += 1
            return validate_weather(json.loads(match[0]))
        payload = self.fetch(params)
        self.connection.execute(
            "INSERT INTO weather VALUES (?, ?, ?)",
            (
                key,
                json.dumps(payload, allow_nan=False),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self.connection.commit()
        return payload


def fill_weather(row: dict[str, Any], client: WeatherClient) -> str:
    """Fill only missing weather fields using the nearest start-time hour.

    Input: Mutable summary row and cached weather client.
    Output: Lookup outcome; valid existing measurements remain unchanged.
    """
    if all(
        row.get(key) is not None
        for key in ("temperature_c", "relative_humidity_pct")
    ):
        return "already_complete"
    request = weather_request(row)
    if request is None:
        return "missing_location_or_time"
    params, hour = request
    hourly = client.lookup(params)["hourly"]
    if hour not in hourly["time"]:
        return "hour_unavailable"
    index = hourly["time"].index(hour)
    temperature = numeric(hourly["temperature_2m"][index])
    humidity = numeric(hourly["relative_humidity_2m"][index], 0)
    if row.get("temperature_c") is None:
        row["temperature_c"] = temperature
    if row.get("relative_humidity_pct") is None:
        row["relative_humidity_pct"] = (
            humidity if humidity is not None and humidity <= 100 else None
        )
    return "looked_up"


def write_weather_rows(
    source: Path, output: Path, client: WeatherClient
) -> dict[str, int]:
    """Stream summary rows through enrichment while preserving IDs and order.

    Input: Summary gzip, staging path, and weather client.
    Output: Row, missing-field, and lookup counts; invalid schema/IDs fail.
    """
    counts: Counter[str] = Counter()
    seen: set[int] = set()
    last_status = time.monotonic()
    with gzip.open(source, "rb") as incoming, gzip_output(output) as outgoing:
        while line := incoming.readline(MAX_RECORD_BYTES + 1):
            if len(line) > MAX_RECORD_BYTES:
                raise ValueError("Summary record too large")
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != set(FIELDS):
                raise ValueError("Expected current summary schema")
            workout_id = identifier(row["workout_id"])
            identifier(row["user_id"])
            if workout_id in seen:
                raise ValueError("Duplicate workout ID")
            seen.add(workout_id)
            counts[fill_weather(row, client)] += 1
            counts["records"] += 1
            counts["missing_temperature"] += row["temperature_c"] is None
            counts["missing_humidity"] += row["relative_humidity_pct"] is None
            outgoing.write(encoded(row))
            if (
                counts["records"] % 1000 == 0
                or time.monotonic() - last_status >= 10
            ):
                status(
                    "Weather row progress",
                    records=counts["records"],
                    http_attempts=client.requests,
                    cache_hits=client.cache_hits,
                    missing_temperature=counts["missing_temperature"],
                    missing_humidity=counts["missing_humidity"],
                )
                last_status = time.monotonic()
    return dict(counts)


def enrich_weather(
    source: Path, output: Path, cache: Path, *, max_requests: int = 1000
) -> dict[str, Any]:
    """Enrich an existing summary without rebuilding raw datasets.

    Input: Schema-3 archive/manifest, new output, persistent SQLite cache.
    Output: Enriched gzip/manifest; failures preserve sources and cache.
    """
    status("Weather enrichment: validating input")
    report_path = output.with_suffix(".build.json")
    source_report = source.with_suffix(".build.json")
    paths = (source, source_report, output, report_path, cache)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError(
            "Source, output, manifest, and cache paths must differ"
        )
    for path in (output, report_path, cache):
        if path.resolve().is_relative_to((PROCESSED.parent / "raw").resolve()):
            raise ValueError("Cannot write inside raw storage")
    if output.exists() or report_path.exists():
        raise ValueError("Weather output must be new")
    report = json.loads(source_report.read_text(encoding="utf-8"))
    if (
        report.get("schema_version") != 3
        or sha256(source) != report["output_sha256"]
    ):
        raise ValueError("Expected verified schema-3 summary")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    status(
        "Weather enrichment started",
        records=report["matched_workouts"],
        http_budget=max_requests,
    )
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=".combine-"
    ) as tmp:
        staging = Path(tmp)
        with closing(sqlite3.connect(cache)) as connection:
            client = WeatherClient(connection, max_requests)
            counts = write_weather_rows(source, staging / "data.gz", client)
        if counts.get("records", 0) != report["matched_workouts"]:
            raise ValueError("Enriched count differs from source manifest")
        complete = not counts.get("missing_temperature", 0) and not counts.get(
            "missing_humidity", 0
        )
        report.update(
            {
                "status": "weather_enriched"
                if complete
                else "weather_partial",
                "weather_source_sha256": report["output_sha256"],
                "output_sha256": sha256(staging / "data.gz"),
                "weather_definition": {
                    "provider": "Open-Meteo",
                    "endpoint": WEATHER_URL,
                    "model": "era5",
                    "variables": WEATHER_VARIABLES,
                    "matching": "Nearest UTC start hour; half-hour ties up",
                    "coordinates": "Start coordinates rounded to 4 decimals",
                    "scope": "Start conditions, not workout-period averages",
                    "attribution": "https://open-meteo.com/ (CC BY 4.0)",
                    "counts": counts,
                    "http_attempts": client.requests,
                    "cache_hits": client.cache_hits,
                },
            }
        )
        (staging / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        publish_file(staging / "data.gz", output)
        publish_file(staging / "report.json", report_path)
    status(
        "Weather enrichment published",
        result=report["status"],
        records=counts.get("records", 0),
        missing_temperature=counts.get("missing_temperature", 0),
        missing_humidity=counts.get("missing_humidity", 0),
    )
    return report


def index_raw_hr(
    connection: sqlite3.Connection, source: Path
) -> dict[str, int]:
    """Filter raw HR records into a temporary disk-backed join index.

    Input: SQLite connection and original gzip dictionary-lines archive.
    Output: Raw and selected counts; duplicate outdoor IDs fail the build.
    """
    connection.execute(
        "CREATE TABLE hr (id INTEGER PRIMARY KEY, data BLOB, matched INTEGER)"
    )
    scanned = selected = 0
    last_status = time.monotonic()
    for row in records(source):
        scanned += 1
        if row.get("sport") == "run":
            connection.execute(
                "INSERT INTO hr VALUES (?, ?, 0)",
                (identifier(row.get("id")), encoded(row)),
            )
            selected += 1
        if scanned % 10_000 == 0 or time.monotonic() - last_status >= 10:
            status(
                "HR scan progress", raw_records=scanned, outdoor_runs=selected
            )
            last_status = time.monotonic()
    connection.commit()
    connection.execute("CREATE TABLE seen (id INTEGER PRIMARY KEY)")
    return {"raw_hr_records": scanned, "hr_records": selected}


def summarize_matches(
    connection: sqlite3.Connection, source: Path, destination: Path
) -> dict[str, int]:
    """Filter Meta, join by workout ID, and write final summaries directly.

    Input: HR index, raw Meta gzip archive, and new staging output.
    Output: Reconciled counts; mismatched users or duplicate IDs fail.
    """
    scanned = selected = matched = 0
    last_status = time.monotonic()
    with gzip_output(destination) as stream:
        for meta in records(source, fast=False):
            scanned += 1
            if time.monotonic() - last_status >= 10:
                status(
                    "Meta scan progress",
                    raw_records=scanned,
                    outdoor_runs=selected,
                    matched_workouts=matched,
                )
                last_status = time.monotonic()
            if meta.get("sport") != "run":
                continue
            selected += 1
            workout_id = identifier(meta.get("id"))
            connection.execute("INSERT INTO seen VALUES (?)", (workout_id,))
            match = connection.execute(
                "SELECT data FROM hr WHERE id = ?", (workout_id,)
            ).fetchone()
            if match is not None:
                row = joined_record(json.loads(match[0]), meta)
                stream.write(encoded(summarize_workout(row)))
                connection.execute(
                    "UPDATE hr SET matched = 1 WHERE id = ?", (workout_id,)
                )
                matched += 1
            if selected % 10_000 == 0:
                print(f"Scanned {selected:,} outdoor Meta runs", flush=True)
    unmatched = connection.execute(
        "SELECT count(*) FROM hr WHERE matched = 0"
    ).fetchone()[0]
    return {
        "raw_meta_records": scanned,
        "meta_records": selected,
        "matched_workouts": matched,
        "unmatched_hr": unmatched,
        "unmatched_meta": selected - matched,
    }


def build_from_raw(
    hr_path: Path, meta_path: Path, output: Path
) -> dict[str, Any]:
    """Build the current schema from both original compressed datasets.

    Input: Raw gzip archives and a new output path outside raw storage.
    Output: Summary gzip and manifest; temporary index is always cleaned up.
    """
    status("Raw processing started", hr=hr_path.name, meta=meta_path.name)
    report_path = output.with_suffix(".build.json")
    sources = {hr_path.resolve(), meta_path.resolve()}
    if len(sources) != 2:
        raise ValueError("HR and Meta sources must differ")
    for path in (output, report_path):
        if path.resolve() in sources or path.exists():
            raise ValueError("Destination must be new and differ from sources")
        if path.resolve().is_relative_to((PROCESSED.parent / "raw").resolve()):
            raise ValueError("Cannot publish inside raw source storage")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=".combine-"
    ) as directory:
        staging = Path(directory)
        with closing(sqlite3.connect(staging / "index.sqlite")) as connection:
            status("Stage 1: filter and index raw HR workouts")
            counts = index_raw_hr(connection, hr_path)
            status(
                "Stage 2: filter Meta, join workouts, and summarize", **counts
            )
            counts.update(
                summarize_matches(connection, meta_path, staging / "data.gz")
            )
        if not counts["matched_workouts"]:
            raise ValueError("No matching outdoor running workouts")
        return publish_raw_build(hr_path, meta_path, output, staging, counts)


def publish_raw_build(
    hr_path: Path,
    meta_path: Path,
    output: Path,
    staging: Path,
    counts: dict[str, int],
) -> dict[str, Any]:
    """Publish a completed raw build from its verified staging directory.

    Input: Source paths, staged summary, output path, and reconciled counts.
    Output: Published gzip archive and reproducibility manifest.
    """
    status("Stage 3: calculate raw-source and output checksums")
    report_path = output.with_suffix(".build.json")
    report = {
        "schema_version": 3,
        "status": "weather_pending",
        "required_fields": FIELDS,
        **counts,
        "source_sha256": {
            "hr": sha256(hr_path),
            "meta": sha256(meta_path),
        },
        "output_sha256": sha256(staging / "data.gz"),
        "record_order": "Outdoor Meta source order; inner join by ID",
        "filter": "sport == run in both sources; treadmill excluded",
        "overlap_precedence": "Meta overwrites HR except timestamps",
        "pace_definition": (
            "Meta seconds / 60 / (Meta kilometres / 1.609344)"
        ),
        "heart_rate_definition": "Trapezoidal time-weighted measured BPM",
        "coordinate_definition": "First valid paired coordinates",
        "missing_values": "Null; no imputation or measurement filtering",
        "weather_definition": "Null pending separate enrichment",
    }
    (staging / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    publish_file(staging / "data.gz", output)
    publish_file(staging / "report.json", report_path)
    status(
        "Summary published",
        records=report["matched_workouts"],
        compressed_bytes=output.stat().st_size,
    )
    return report


def average_heart_rate(row: dict[str, Any]) -> float | None:
    """Calculate trapezoidal time-weighted heart rate, without gap imputation.

    Input: Aligned BPM and Unix-second arrays.
    Output: Mean BPM, or None for invalid/missing samples or time intervals.
    """
    rates, times = row.get("heart_rate"), row.get("hr_timestamp")
    if not isinstance(rates, list) or not isinstance(times, list):
        return None
    if len(rates) != len(times) or len(rates) < 2:
        return None
    bpm = [numeric(value, 0) for value in rates]
    seconds = [numeric(value) for value in times]
    total = weighted = 0.0
    for index in range(1, len(rates)):
        left, right = bpm[index - 1], bpm[index]
        start, end = seconds[index - 1], seconds[index]
        if left is None or right is None or start is None or end is None:
            return None
        if left <= 0 or right <= 0 or end <= start:
            return None
        total += end - start
        weighted += (end - start) * (left + right) / 2
    return numeric(weighted / total, 0)


def start_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """Extract the first valid coordinate pair and first HR sample time.

    Input: Flat joined workout with original arrays.
    Output: Scalar start metadata; unavailable values remain null.
    """
    result: dict[str, Any] = dict.fromkeys(
        ("latitude", "longitude", "started_at_utc")
    )
    latitudes, longitudes = row.get("latitude"), row.get("longitude")
    if isinstance(latitudes, list) and isinstance(longitudes, list):
        for lat, lon in zip(latitudes, longitudes, strict=False):
            lat, lon = numeric(lat), numeric(lon)
            if lat is not None and lon is not None:
                if -90 <= lat <= 90 and -180 <= lon <= 180:
                    result.update(latitude=lat, longitude=lon)
                    break
    times = row.get("hr_timestamp")
    timestamp = (
        numeric(times[0]) if isinstance(times, list) and times else None
    )
    if timestamp is not None:
        try:
            result["started_at_utc"] = (
                datetime.fromtimestamp(timestamp, timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )
        except (ValueError, OverflowError, OSError):
            pass
    return result


def summarize_workout(row: dict[str, Any]) -> dict[str, Any]:
    """Build scalar features without using pace as an input.

    Input: Flat outdoor workout; source distance is km and duration seconds.
    Output: Planned schema with null invalid values and pending weather.
    """
    if row.get("sport") != "run":
        raise ValueError("Expected outdoor running records")
    distance = numeric(row.get("distance"), 0)
    miles = distance / KM_PER_MILE if distance and distance > 0 else None
    duration = numeric(row.get("duration"), 0)
    pace = duration / 60 / miles if duration and miles else None
    return {
        "workout_id": identifier(row.get("workout_id")),
        "user_id": identifier(row.get("user_id")),
        **start_metadata(row),
        "distance_miles": miles,
        "elevation_gain_m": numeric(row.get("ascent"), 0),
        "elevation_loss_m": numeric(row.get("descent"), 0),
        "average_heart_rate_bpm": average_heart_rate(row),
        "temperature_c": None,
        "relative_humidity_pct": None,
        "pace_min_per_mile": numeric(pace, 0),
    }


def flatten_archive(
    source: Path,
    output: Path,
    *,
    replace: bool = False,
) -> dict[str, Any]:
    """Summarize a verified joined archive without mutating raw sources.

    Input: Joined archive, output path, and explicit replacement permission.
    Output: Summary archive and manifest; conversion failures preserve input.
    """
    report_path = output.with_suffix(".build.json")
    if (output.exists() or report_path.exists()) and not replace:
        raise ValueError(
            "Output exists; replacement requires explicit permission"
        )
    if output.resolve().is_relative_to((PROCESSED.parent / "raw").resolve()):
        raise ValueError("Cannot write inside raw source storage")
    report = json.loads(source.with_suffix(".build.json").read_text())
    if report.get("schema_version") not in (1, 2):
        raise ValueError("Expected joined schema version 1 or 2")
    previous_hash = sha256(source)
    if previous_hash != report["output_sha256"]:
        raise ValueError("Source checksum differs from manifest")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=".combine-"
    ) as tmp:
        staging = Path(tmp)
        count = write_flattened(source, staging / "data.gz")
        if count != report["matched_workouts"]:
            raise ValueError("Migrated count differs from source manifest")
        report.pop("fields", None)
        report.pop("weather", None)
        report.pop("removed_fields", None)
        report.pop("overlap_precedence", None)
        report.update(
            {
                "schema_version": 3,
                "status": "weather_pending",
                "required_fields": FIELDS,
                "pace_definition": "duration seconds / 60 / distance miles",
                "heart_rate_definition": (
                    "Trapezoidal BPM average; invalid arrays yield null; "
                    "measured during workout, unavailable before a planned run"
                ),
                "coordinate_definition": "First valid paired HR coordinates",
                "missing_values": "Null; no imputation or row removal",
                "weather_definition": "Null pending separate enrichment",
                "flattened_from_sha256": previous_hash,
                "output_sha256": sha256(staging / "data.gz"),
            }
        )
        (staging / "report.json").write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
        publish_file(staging / "data.gz", output)
        publish_file(staging / "report.json", report_path)
    return report


def write_flattened(source: Path, destination: Path) -> int:
    """Stream nested or flat joined records into scalar summaries.

    Input: Joined gzip source and new temporary destination path.
    Output: Written row count; duplicate or inconsistent IDs fail conversion.
    """
    seen: set[int] = set()
    with gzip.open(source, "rt", encoding="utf-8") as incoming:
        with destination.open("xb") as raw:
            with gzip.GzipFile(
                fileobj=raw,
                filename="",
                mode="wb",
                mtime=0,
                compresslevel=1,
            ) as outgoing:
                for line in incoming:
                    original = json.loads(line)
                    row = (
                        joined_record(original["hr"], original["meta"])
                        if "hr" in original
                        else original
                    )
                    if (
                        row["workout_id"] != original["workout_id"]
                        or row["user_id"] != original["user_id"]
                    ):
                        raise ValueError("Source identifier aliases differ")
                    if row["workout_id"] in seen:
                        raise ValueError("Duplicate workout ID")
                    seen.add(row["workout_id"])
                    outgoing.write(encoded(summarize_workout(row)))
                    if len(seen) % 10_000 == 0:
                        print(f"Flattened {len(seen):,} workouts", flush=True)
    return len(seen)


def main() -> None:
    """Run the complete pipeline or an explicitly selected processing stage.

    Input: Optional source, stage, path, budget, and splitting arguments.
    Output: Pipeline artifacts and immediate console status messages.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        nargs="?",
        help="Optional existing joined archive to migrate",
    )
    raw = PROCESSED.parent / "raw"
    parser.add_argument("--hr", type=Path)
    parser.add_argument("--meta", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED / "final/planned-workouts.json.gz",
    )
    parser.add_argument("--replace", action="store_true")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Build a summary without weather or splitting",
    )
    parser.add_argument(
        "--weather-output",
        type=Path,
        default=PROCESSED / "final/weather-workouts.json.gz",
    )
    parser.add_argument(
        "--weather-input",
        type=Path,
        help="Fill missing weather in an existing summary",
    )
    parser.add_argument(
        "--weather-cache",
        type=Path,
        default=PROCESSED / "weather-cache.sqlite",
    )
    parser.add_argument(
        "--max-weather-requests",
        type=int,
        default=1000,
        help="HTTP attempt budget; 0 uses cached responses only",
    )
    parser.add_argument("--split-input", type=Path)
    parser.add_argument(
        "--training-output",
        type=Path,
        default=PROCESSED / "final/training-workouts.json.gz",
    )
    parser.add_argument(
        "--testing-output",
        type=Path,
        default=PROCESSED.parent / "testing/testing-workouts.json.gz",
    )
    parser.add_argument("--test-size", type=int, default=23580)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--allow-missing-weather", action="store_true")
    parser.add_argument(
        "--weather-provider", choices=("era5", "open-meteo"), default="era5"
    )
    parser.add_argument(
        "--era5-cache", type=Path, default=PROCESSED / "era5-cache"
    )
    parser.add_argument(
        "--era5-plan-only",
        action="store_true",
        help="Write required ERA5 requests without downloading",
    )
    parser.add_argument(
        "--download-era5-only",
        action="store_true",
        help="Automatically download required ERA5 files only",
    )
    parser.add_argument(
        "--cloud-step",
        action="store_true",
        help="Extract one cloud weather field, save scalars, and pause",
    )
    args = parser.parse_args()
    if args.cloud_step:
        run_cloud_step_command(parser, args)
        return
    if args.era5_plan_only or args.download_era5_only:
        run_era5_download_command(parser, args)
        return
    if args.split_input is not None:
        run_split_command(parser, args)
        return
    if args.weather_input is not None:
        run_weather_command(parser, args)
        return
    if args.source is None and not args.summary_only:
        if args.replace:
            parser.error("--replace is migration-only")
        run_complete_command(args)
        return
    if args.source is not None:
        if args.hr or args.meta:
            parser.error("Use either a joined source or --hr/--meta")
        flatten_archive(args.source, args.output, replace=args.replace)
    else:
        if args.replace:
            parser.error(
                "Raw builds require a new output; --replace is migration-only"
            )
        build_from_raw(
            args.hr or raw / "endomondoHR.json.gzip",
            args.meta or raw / "endomondoMeta.json.gzip",
            args.output,
        )
    print("Flattening succeeded")


def verified_summary(path: Path) -> dict[str, Any]:
    """Check an existing summary before reusing a completed pipeline stage.

    Input: Dataset path and adjacent schema-version-3 manifest.
    Output: Verified manifest; corrupt or inconsistent stages raise ValueError.
    """
    report = json.loads(
        path.with_suffix(".build.json").read_text(encoding="utf-8")
    )
    if (
        report.get("schema_version") != 3
        or sha256(path) != report["output_sha256"]
    ):
        raise ValueError(
            "Existing pipeline artifact failed checksum/schema verification"
        )
    ids = [row["workout_id"] for row in summary_rows(path)]
    if len(ids) != report["matched_workouts"] or len(set(ids)) != len(ids):
        raise ValueError(
            "Existing pipeline artifact has inconsistent counts/IDs"
        )
    return report


def run_complete_command(args: Any) -> None:
    """Run summary generation, weather retrieval, and stratified splitting.

    Input: CLI arguments; verified stages and cache are reused.
    Output: Training/testing datasets, or an explicit resumable failure status.
    """
    status("Complete dataset pipeline started")
    paths = (
        args.output,
        args.weather_output,
        args.training_output,
        args.testing_output,
    )
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Pipeline outputs must have distinct paths")
    summary = prepare_summary(args)
    if args.weather_output.exists():
        weather = verified_summary(args.weather_output)
        if weather.get("weather_source_sha256") != summary["output_sha256"]:
            raise ValueError(
                "Existing weather dataset belongs to another summary"
            )
        expected_provider = (
            "Copernicus ERA5"
            if args.weather_provider == "era5"
            else "Open-Meteo"
        )
        if (
            weather.get("weather_definition", {}).get("provider")
            != expected_provider
        ):
            raise ValueError(
                "Existing weather uses another provider; "
                "choose a new --weather-output"
            )
        status(
            "Reusing verified weather dataset",
            records=weather["matched_workouts"],
        )
    else:
        status("Next stage: retrieve temperature and humidity")
        weather = enrich_selected_weather(
            args, args.output, args.weather_output
        )
    status(
        "Next stage: stratified training/testing split",
        test_size=args.test_size,
    )
    prepare_partitions(args, weather)
    status(
        "COMPLETE: training/testing datasets published",
        training_records=weather["matched_workouts"] - args.test_size,
        testing_records=args.test_size,
    )


def prepare_summary(args: Any) -> dict[str, Any]:
    """Build the raw summary or reuse a verified existing summary.

    Input: Pipeline CLI arguments with summary and optional raw-source paths.
    Output: Verified summary build manifest.
    """
    if args.output.exists():
        report = verified_summary(args.output)
        status("Reusing verified summary", records=report["matched_workouts"])
        return report
    raw = PROCESSED.parent / "raw"
    return build_from_raw(
        args.hr or raw / "endomondoHR.json.gzip",
        args.meta or raw / "endomondoMeta.json.gzip",
        args.output,
    )


def prepare_partitions(args: Any, weather: dict[str, Any]) -> None:
    """Create the split or verify an already completed matching split.

    Input: Pipeline arguments and verified weather manifest.
    Output: New partitions or confirmed reusable existing partitions.
    """
    paths = (args.training_output, args.testing_output)
    if not any(path.exists() for path in paths):
        split_dataset(
            args.weather_output,
            *paths,
            test_size=args.test_size,
            seed=args.split_seed,
            allow_missing_weather=args.allow_missing_weather,
        )
        return
    reports = [verified_summary(path) for path in paths]
    for report in reports:
        split = report.get("split", {})
        expected = (weather["output_sha256"], args.split_seed, args.test_size)
        actual = (
            split.get("source_sha256"),
            split.get("seed"),
            split.get("test_records"),
        )
        if actual != expected:
            raise ValueError(
                "Existing partitions use another dataset or split"
            )
    train_ids, test_ids = [
        {row["workout_id"] for row in summary_rows(path)} for path in paths
    ]
    if (
        train_ids & test_ids
        or len(test_ids) != args.test_size
        or len(train_ids | test_ids) != weather["matched_workouts"]
    ):
        raise ValueError(
            "Existing partitions overlap or have wrong total count"
        )
    status("Reusing verified training/testing partitions")


def run_weather_command(parser: argparse.ArgumentParser, args: Any) -> None:
    """Validate weather-mode flags and dispatch summary enrichment.

    Input: CLI parser and parsed arguments.
    Output: New weather-enriched summary or an actionable CLI error.
    """
    if args.source or args.hr or args.meta or args.replace:
        parser.error(
            "--weather-input cannot be combined with raw/migration flags"
        )
    enrich_selected_weather(args, args.weather_input, args.output)
    print("Weather enrichment succeeded")


def enrich_selected_weather(
    args: Any, source: Path, output: Path
) -> dict[str, Any]:
    """Dispatch enrichment to the explicitly selected weather source.

    Input: CLI settings and summary/output paths.
    Output: Provider-specific weather dataset manifest.
    """
    if args.weather_provider == "era5":
        return enrich_era5(source, output, args.era5_cache)
    return enrich_weather(
        source,
        output,
        args.weather_cache,
        max_requests=args.max_weather_requests,
    )


def run_era5_download_command(
    parser: argparse.ArgumentParser, args: Any
) -> None:
    """Plan or automatically download ERA5 blocks without running other stages.

    Input: CLI settings and an existing summary selected by --weather-input.
    Output: Local plan, downloaded files, and progress messages.
    """
    if args.source or args.split_input or args.replace or args.summary_only:
        parser.error("ERA5 download mode requires an existing summary")
    source = args.weather_input or args.output
    plan = plan_era5_downloads(source, args.era5_cache)
    if args.download_era5_only:
        download_era5(plan, args.era5_cache)
        status("All required ERA5 files downloaded", files=len(plan["jobs"]))


def run_split_command(parser: argparse.ArgumentParser, args: Any) -> None:
    """Validate split-mode flags and publish training/testing partitions.

    Input: CLI parser and split arguments.
    Output: Exact-size holdout, complementary training archive, and manifests.
    """
    if (
        args.source
        or args.hr
        or args.meta
        or args.replace
        or args.weather_input
    ):
        parser.error(
            "--split-input cannot be combined with build/weather modes"
        )
    split_dataset(
        args.split_input,
        args.training_output,
        args.testing_output,
        test_size=args.test_size,
        seed=args.split_seed,
        allow_missing_weather=args.allow_missing_weather,
    )
    print("Stratified splitting succeeded")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        RuntimeError,
        EOFError,
        sqlite3.Error,
    ) as error:
        status("STOPPED: dataset pipeline is not complete", reason=str(error))
        status("Keep the cache; rerun this command to resume cached progress")
        raise SystemExit(1) from error
