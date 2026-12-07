"""Preserve the older preprint's prediction columns from return-bearing Parquets."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


SOURCE_TABLES = {
    "live_oos_predictions": ("pred", 8_409_351),
    "oos_predictions": ("prediction", 25_827_598),
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export(source_root: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for name, (prediction, expected_rows) in SOURCE_TABLES.items():
        file_name = f"{name}.parquet"
        source_path = source_root / file_name
        saved = pq.ParquetFile(source_path)
        if saved.metadata.num_rows != expected_rows:
            raise ValueError(f"{source_path} does not contain the expected {expected_rows} rows")
        columns = ["date", "ticker", prediction]
        target = output / file_name
        schema = pa.schema([saved.schema_arrow.field(column) for column in columns])
        with pq.ParquetWriter(target, schema, compression="zstd") as writer:
            for batch in saved.iter_batches(columns=columns, batch_size=131_072):
                writer.write_batch(batch.replace_schema_metadata(None))
        generated = pq.ParquetFile(target)
        if generated.schema.names != columns or generated.metadata.num_rows != expected_rows:
            raise ValueError(f"Unexpected schema or row count for {target}")
        for original, archived in zip(
            saved.iter_batches(columns=columns, batch_size=131_072),
            generated.iter_batches(batch_size=131_072),
            strict=True,
        ):
            if not original.equals(archived):
                raise ValueError(f"The exported columns differ from {source_path}")
        manifest[file_name] = {
            "rows": expected_rows,
            "columns": columns,
            "source_sha256": sha256(source_path),
            "sha256": sha256(target),
            "bytes": target.stat().st_size,
        }
        print(f"Verified {expected_rows:,} saved predictions in {file_name}", flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.output)


if __name__ == "__main__":
    main()
