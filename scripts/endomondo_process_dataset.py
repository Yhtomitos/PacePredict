"""Build Endomondo summaries, extract cloud scalars, and split existing data.

Input: Raw HR/Meta archives or verified reusable pipeline artifacts.
Output: Summary, compact cloud progress cache, or training/testing partitions.
The default command pauses; only --cloud-step retrieves one weather field.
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
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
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
    with (
        path.open("xb") as raw,
        gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw,
            mtime=0,
            compresslevel=6,
        ) as stream,
    ):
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
    request = weather_target(row)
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
        or args.replace
        or args.summary_only
        or args.hr
        or args.meta
    ):
        parser.error("--cloud-step is a separate resumable download mode")
    cloud_step(
        args.weather_input or args.output,
        args.era5_cache,
        until=args.cloud_until,
    )


def cloud_one(
    connection: sqlite3.Connection, source: Path, digest: str
) -> int:
    """Commit one field independently so interrupted batches retain progress.

    Input: Open scalar database, source archive, and expected source checksum.
    Output: Transferred bytes; field values and completion committed together.
    """
    connection.execute("BEGIN IMMEDIATE")
    pending = connection.execute(
        "SELECT DISTINCT p.hour, v.variable FROM points p CROSS JOIN "
        "(SELECT ? AS variable UNION ALL SELECT ?) v LEFT JOIN jobs j "
        "ON j.hour=p.hour AND j.variable=v.variable "
        "WHERE j.hour IS NULL ORDER BY p.hour, v.variable DESC LIMIT 1",
        ERA5_VARIABLES,
    ).fetchone()
    if pending is None:
        raise ValueError("No pending cloud field before the requested target")
    transferred = cloud_extract_field(connection, *pending)
    if sha256(source) != digest:
        raise ValueError("Source changed during cloud extraction")
    connection.commit()
    return transferred


def cloud_step(
    source: Path, cache: Path, *, until: int | None = None
) -> dict[str, int]:
    """Extract one field or a bounded batch, then return to the caller.

    Input: Summary, compact cache, and optional cumulative field target.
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
        target = min(
            total,
            completed + 1000,
            until if until is not None else completed + 1,
        )
        transferred = 0
        status(
            "Cloud batch started",
            completed_fields=completed,
            target_fields=target,
            total_fields=total,
        )
        while completed < target:
            transferred += cloud_one(
                connection, source, report["output_sha256"]
            )
            completed += 1
            if completed % 25 == 0 or completed == target:
                status(
                    "Cloud extraction progress",
                    completed_fields=completed,
                    target_fields=target,
                    downloaded_bytes=transferred,
                )
    counts = {
        "completed_fields": completed,
        "total_fields": total,
        "downloaded_bytes": transferred,
    }
    status(
        "PAUSED: cloud extraction checkpoint reached; rerun only to continue",
        **counts,
    )
    return counts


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


STRATUM_BOUNDS = {
    "distance_miles": (3.0, 6.0, 13.0, 26.0),
    "elevation_gain_m": (50.0, 200.0, 500.0, 1000.0),
    "elevation_loss_m": (50.0, 200.0, 500.0, 1000.0),
    "relative_humidity_pct": (40.0, 60.0, 80.0),
    "temperature_c": (0.0, 10.0, 20.0, 30.0),
    "average_heart_rate_bpm": (120.0, 140.0, 160.0, 180.0),
}


def cloud_cache_report(
    connection: sqlite3.Connection, source_digest: str
) -> dict[str, Any]:
    """Validate cache binding/completeness and record object provenance.

    Input: Read-only cache snapshot and checksum of the original summary.
    Output: Aggregate provenance; mismatches or incomplete downloads raise.
    """
    binding = connection.execute(
        "SELECT value FROM metadata WHERE key='binding'"
    ).fetchone()
    expected = encoded(
        {"source_sha256": source_digest, "store": CLOUD_ERA5_URL}
    )
    if binding is None or binding[0] != expected:
        raise ValueError("Cloud scalar cache belongs to another source/store")
    missing = connection.execute(
        "SELECT COUNT(*) FROM (SELECT DISTINCT hour FROM points) p CROSS JOIN "
        "(SELECT ? AS variable UNION ALL SELECT ?) v LEFT JOIN jobs j "
        "ON j.hour=p.hour AND j.variable=v.variable WHERE j.hour IS NULL",
        ERA5_VARIABLES,
    ).fetchone()[0]
    if missing:
        raise ValueError("Cloud field extraction is incomplete")
    digest = hashlib.sha256()
    fields = 0
    for record in connection.execute(
        "SELECT hour, variable, sha256, bytes FROM jobs "
        "ORDER BY hour, variable"
    ):
        digest.update(encoded(record))
        fields += 1
    return {"fields": fields, "source_objects_sha256": digest.hexdigest()}


def cloud_weather_values(
    connection: sqlite3.Connection, row: dict[str, Any]
) -> tuple[float, float]:
    """Look up both weather scalars at this workout's exact matched grid/hour.

    Input: Cache snapshot and original workout coordinates/start timestamp.
    Output: Temperature in Celsius and derived relative humidity in percent.
    """
    point = cloud_point(row)
    if point is None:
        raise ValueError("Workout has no valid weather coordinates/time")
    hour, lat, lon = point
    values = []
    for variable in ERA5_VARIABLES:
        record = connection.execute(
            "SELECT value FROM scalars WHERE hour=? AND variable=? "
            "AND lat=? AND lon=?",
            (hour, variable, lat, lon),
        ).fetchone()
        value = numeric(record[0]) if record else None
        if value is None or value <= 0:
            raise ValueError("Missing or invalid weather scalar for a workout")
        values.append(value)
    humidity = era5_humidity(*values)
    if humidity is None:
        raise ValueError("Cannot derive valid humidity for a workout")
    return values[0] - 273.15, humidity


def write_cloud_weather(
    connection: sqlite3.Connection, source: Path, destination: Path
) -> dict[str, int]:
    """Fill only missing weather fields while preserving workout order/data.

    Input: Cache snapshot, source summary, and private staging gzip path.
    Output: Deterministic JSONL archive and field/record counts.
    """
    counts = {"records": 0, "filled_temperature": 0, "filled_humidity": 0}
    with gzip_output(destination) as stream:
        for row in summary_rows(source):
            temperature, humidity = cloud_weather_values(connection, row)
            for key, value, count in (
                ("temperature_c", temperature, "filled_temperature"),
                ("relative_humidity_pct", humidity, "filled_humidity"),
            ):
                if row[key] is None:
                    row[key] = value
                    counts[count] += 1
            stream.write(encoded(row))
            counts["records"] += 1
            if counts["records"] % 10000 == 0:
                status("Merging cached weather", **counts)
    return counts


def merge_cloud_weather(
    source: Path, output: Path, cache: Path
) -> dict[str, Any]:
    """Publish cached weather into the source dataset or a new summary path.

    Input: Verified summary, output path, and complete local scalar cache.
    Output: Enriched gzip/manifest; no network calls or changes to the cache.
    """
    report = verified_summary(source)
    digest = report["output_sha256"]
    if output.resolve().is_relative_to((PROCESSED.parent / "raw").resolve()):
        raise ValueError("Weather output must be outside original raw storage")
    manifest = output.with_suffix(".build.json")
    if source.resolve() != output.resolve() and (
        output.exists() or manifest.exists()
    ):
        raise ValueError("Weather output must be new or the source itself")
    database = (cache / "cloud-scalars.sqlite").resolve()
    if not database.is_file():
        raise ValueError("Cloud scalar cache does not exist")
    output.parent.mkdir(parents=True, exist_ok=True)
    with closing(
        sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    ) as connection:
        connection.execute("BEGIN")
        provenance = cloud_cache_report(connection, digest)
        with tempfile.TemporaryDirectory(
            dir=output.parent, prefix=".combine-"
        ) as tmp:
            staging = Path(tmp)
            counts = write_cloud_weather(
                connection, source, staging / "data.gz"
            )
            if counts["records"] != report["matched_workouts"]:
                raise ValueError("Weather merge changed the workout count")
            if sha256(source) != digest:
                raise ValueError("Source changed during the weather merge")
            report.update(
                {
                    "status": "weather_enriched",
                    "weather_source_sha256": digest,
                    "output_sha256": sha256(staging / "data.gz"),
                    "weather_definition": {
                        "provider": "Google ARCO-ERA5",
                        "store": CLOUD_ERA5_URL,
                        "matching": "Nearest 0.25-degree grid; "
                        "nearest UTC hour; "
                        "half-hour ties up; grid ties use round-to-even",
                        "temperature": "2m_temperature Kelvin minus 273.15",
                        "humidity": "Magnus 17.625/243.04 from 2m temperature "
                        "and dew point; capped at 100 percent",
                        "scope": "Start conditions; no elevation downscaling",
                        "attribution": "Copernicus C3S ERA5; Google ARCO-ERA5",
                        "counts": counts,
                        **provenance,
                    },
                }
            )
            (staging / "report.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            publish_file(staging / "data.gz", output)
            publish_file(staging / "report.json", manifest)
    status("Cached weather merged and published", **counts)
    return report


def workout_stratum(row: dict[str, Any]) -> tuple[int, ...]:
    """Assign joint context bins, using -1 for missing or invalid values.

    Input: Summary row; ascent and descent are independent features in metres.
    Output: Distance/gain/loss/humidity/temperature/heart-rate bin indices.
    """
    values = {
        "distance_miles": numeric(row.get("distance_miles"), 0),
        "elevation_gain_m": numeric(row.get("elevation_gain_m"), 0),
        "elevation_loss_m": numeric(row.get("elevation_loss_m"), 0),
        "temperature_c": numeric(row.get("temperature_c")),
        "relative_humidity_pct": numeric(row.get("relative_humidity_pct"), 0),
        "average_heart_rate_bpm": numeric(
            row.get("average_heart_rate_bpm"), 0
        ),
    }
    if values["distance_miles"] == 0:
        values["distance_miles"] = None
    if values["average_heart_rate_bpm"] == 0:
        values["average_heart_rate_bpm"] = None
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
        bins = dict(zip(STRATUM_BOUNDS, key, strict=True))
        if not allow_missing_weather and -1 in (
            bins["temperature_c"],
            bins["relative_humidity_pct"],
        ):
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
        "feature_order": list(STRATUM_BOUNDS),
        "bins": "Lower-inclusive; -1 denotes missing/invalid",
        "elevation_definition": "Independent ascent and descent in metres",
        "heart_rate_definition": "Measured average_heart_rate_bpm; "
        "fixed sampling bins, not personalized effort zones",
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


def weather_target(row: dict[str, Any]) -> tuple[dict[str, Any], int] | None:
    """Map workout metadata to nearest-hour ERA5 coordinates in UTC.

    Input: Scalar coordinates and timezone-aware workout start.
    Output: Rounded coordinates and Unix hour, or None if unavailable.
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
    }, int(hour.timestamp())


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
    """Prepare a summary or run an explicitly selected processing stage.

    Input: Optional source, stage, path, and splitting arguments.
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
        "--weather-input",
        type=Path,
        help="Fill missing weather in an existing summary",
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
        "--era5-cache", type=Path, default=PROCESSED / "era5-cache"
    )
    parser.add_argument(
        "--cloud-step",
        action="store_true",
        help="Extract one cloud weather field, save scalars, and pause",
    )
    parser.add_argument(
        "--cloud-until",
        type=int,
        help="Cumulative completed-field checkpoint; at most 1000 per run",
    )
    parser.add_argument(
        "--merge-cloud-weather",
        action="store_true",
        help="Merge completed cloud scalars locally into --output",
    )
    args = parser.parse_args()
    if args.merge_cloud_weather:
        run_cloud_merge_command(parser, args)
        return
    validate_cloud_target(parser, args)
    if args.cloud_step:
        run_cloud_step_command(parser, args)
        return
    if args.split_input is not None:
        run_split_command(parser, args)
        return
    if args.weather_input is not None:
        parser.error(
            "--weather-input requires a cloud extraction or merge mode"
        )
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


def validate_cloud_target(parser: argparse.ArgumentParser, args: Any) -> None:
    """Reject checkpoints outside extraction mode.

    Input: Parsed CLI arguments.
    Output: Argument error for invalid checkpoint settings.
    """
    if args.cloud_until is not None and (
        not args.cloud_step or args.cloud_until < 1
    ):
        parser.error(
            "--cloud-until requires --cloud-step and a positive target"
        )


def run_cloud_merge_command(
    parser: argparse.ArgumentParser, args: Any
) -> None:
    """Route explicit local merging without downloading or splitting.

    Input: Parsed CLI settings.
    Output: In-place or new-path enriched summary with verified manifest.
    """
    if (
        args.cloud_step
        or args.cloud_until is not None
        or args.source
        or args.split_input
        or args.hr
        or args.meta
        or args.replace
        or args.summary_only
    ):
        parser.error(
            "--merge-cloud-weather cannot be combined with other stages"
        )
    merge_cloud_weather(
        args.weather_input or args.output, args.output, args.era5_cache
    )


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
    """Build or verify the summary, then pause without starting downloads.

    Input: CLI raw-source and summary-output settings.
    Output: Verified summary and explicit instructions for manual cloud steps.
    """
    status("Preparing dataset summary; automatic downloads are disabled")
    prepare_summary(args)
    status("PAUSED: run --cloud-step only when ready for one field download")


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
