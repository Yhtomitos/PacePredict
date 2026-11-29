"""Build, enrich, and split Endomondo datasets with console progress.

Input: Raw HR/Meta archives or verified reusable pipeline artifacts.
Output: Summary, weather-enriched pool, and training/testing partitions.
Use --summary-only to stop before network retrieval and stratified splitting.
"""

import argparse
import ast
import gzip
import hashlib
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
    args = parser.parse_args()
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
        status(
            "Reusing verified weather dataset",
            records=weather["matched_workouts"],
        )
    else:
        status("Next stage: retrieve temperature and humidity")
        weather = enrich_weather(
            args.output,
            args.weather_output,
            args.weather_cache,
            max_requests=args.max_weather_requests,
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
    enrich_weather(
        args.weather_input,
        args.output,
        args.weather_cache,
        max_requests=args.max_weather_requests,
    )
    print("Weather enrichment succeeded")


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
