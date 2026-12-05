"""Local HTTP interface. No remote model upload and no implied production authentication."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import __version__
from .demo import demo_batch
from .engine import Policy, plan_batch
from .store import ConflictError, NotFoundError, SQLiteStore

MAX_BODY = 5 * 1024 * 1024
MAX_RECORDS = 10_000
STATIC = Path(__file__).parent / "static"


class StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BatchBody(StrictBody):
    name: str = Field(min_length=1, max_length=200)
    labels: list[str]
    model: dict
    records: list[dict]
    policy: dict


class TextBody(StrictBody):
    name: str = Field(min_length=1, max_length=200)
    records: list[dict]
    policy: dict


class ReviewBody(StrictBody):
    action: str
    label: str | None = None
    reviewer: str = Field(min_length=1, max_length=100)
    notes: str = Field(default="", max_length=2000)
    expected_revision: int = Field(ge=0)


class PolicyBody(StrictBody):
    policy: dict


class CapacityBody(StrictBody):
    additional: int = Field(ge=1, le=MAX_RECORDS)
    actor: str = Field(min_length=1, max_length=100)
    expected_revision: int = Field(ge=0)


async def read_json(request: Request, schema):
    chunks = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY:
            raise HTTPException(413, "Request is larger than 5 MiB")
        chunks.append(chunk)
    try:
        payload = json.loads(b"".join(chunks))
        return schema.model_validate(payload)
    except (ValueError, ValidationError) as exc:
        # Do not echo request text or per-person input values into errors/logs.
        raise HTTPException(
            422, "Invalid request structure; check the documented fields and limits"
        ) from exc


def policy_from_dict(value: dict) -> Policy:
    try:
        return Policy(**value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, "Invalid policy configuration") from exc


def validate_text_records(records: list[dict]) -> tuple[list[str], list[str]]:
    if not 1 <= len(records) <= MAX_RECORDS:
        raise ValueError("Batch must contain 1..10000 records")
    ids, texts = [], []
    for record in records:
        if not isinstance(record, dict) or set(record) != {"id", "text"}:
            raise ValueError("Text rows require exactly id and text")
        identifier, text = record["id"], record["text"]
        if not isinstance(identifier, str) or not identifier.strip() or len(identifier) > 200:
            raise ValueError("Record ids must be nonempty strings up to 200 characters")
        if identifier in ids:
            raise ValueError("Duplicate record id")
        if not isinstance(text, str) or not text.strip() or len(text) > 20_000:
            raise ValueError("Text must be nonblank and at most 20000 characters")
        ids.append(identifier)
        texts.append(text)
    return ids, texts


def csv_cell(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, allow_nan=False)
    result = str(value)
    # Spreadsheet formula injection guard. Quotes alone do not prevent spreadsheet execution.
    if result.lstrip().startswith(("=", "+", "-", "@")) or result.startswith(("\t", "\r")):
        result = "'" + result
    return result


def create_app(
    db_path: Path,
    model_dir: Path | None = None,
    default_policy: dict | None = None,
    token: str | None = None,
) -> FastAPI:
    store = SQLiteStore(Path(db_path))
    scorer = None
    if model_dir is not None:
        from .text_model import TextModel

        scorer = TextModel.load(Path(model_dir))
    app = FastAPI(
        title="ReviewFlow local prototype",
        version=__version__,
        docs_url="/api/docs",
        redoc_url=None,
    )
    app.state.store, app.state.scorer = store, scorer
    app.state.default_policy = default_policy or {}
    app.state.token = token or None

    @app.middleware("http")
    async def local_boundary(request: Request, call_next):
        # Only loopback hosts. Host allowlisting also narrows DNS-rebinding exposure.
        if request.url.hostname not in {"127.0.0.1", "localhost", "::1", "testserver"}:
            return JSONResponse({"detail": "Local loopback host required"}, status_code=403)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin:
                parsed = urlparse(origin)
                if parsed.scheme not in {"http", "https"} or parsed.netloc != request.url.netloc:
                    return JSONResponse({"detail": "Same-origin request required"}, status_code=403)
            length = request.headers.get("content-length")
            if length:
                try:
                    too_large = int(length) > MAX_BODY
                except ValueError:
                    return JSONResponse({"detail": "Invalid content length"}, status_code=400)
                if too_large:
                    return JSONResponse({"detail": "Request is larger than 5 MiB"}, status_code=413)
            if app.state.token and request.headers.get("x-reviewflow-token") != app.state.token:
                return JSONResponse({"detail": "Write token required"}, status_code=401)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(NotFoundError)
    async def missing_handler(request, exc):
        return JSONResponse({"detail": "Batch or record not found"}, status_code=404)

    @app.exception_handler(ConflictError)
    async def conflict_handler(request, exc):
        return JSONResponse(
            {"detail": "Record or batch changed; refresh before submitting again"}, status_code=409
        )

    @app.exception_handler(ValueError)
    async def validation_handler(request, exc):
        return JSONResponse(
            {"detail": "Input violates the batch, label or review contract"}, status_code=422
        )

    @app.exception_handler(Exception)
    async def unexpected_handler(request, exc):
        return JSONResponse({"detail": "Unexpected server error"}, status_code=500)

    def persist(name, labels, model, records, policy):
        if not name.strip():
            raise ValueError("Batch name cannot be blank")
        if len(json.dumps(model, allow_nan=False)) > 20_000:
            raise ValueError("Model metadata too large")
        chosen = policy_from_dict(policy)
        planned = plan_batch(labels, records, chosen)
        return store.create_batch(
            name=name.strip(), labels=labels, model=model, policy=policy, planned=planned
        )

    def score_records(records):
        if scorer is None:
            raise HTTPException(
                503, "No trusted text model configured; use imported scores or the fictional demo"
            )
        ids, texts = validate_text_records(records)
        scores = scorer.score(texts)
        return [
            {"id": identifier, "text": text, "scores": p}
            for identifier, text, p in zip(ids, texts, scores, strict=True)
        ]

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__, "mode": "local_prototype"}

    @app.get("/api/meta")
    def meta():
        return {
            "model_available": scorer is not None,
            "model": scorer.metadata if scorer else None,
            "labels": scorer.labels if scorer else [],
            "max_records": MAX_RECORDS,
            "model_limitations": [
                "Local research prototype, not a production service.",
                "Intent is not urgency, department truth, financial approval or fraud.",
                "Reviewer feedback is separate from independent ground truth.",
            ],
            "notice": "Local state may contain customer text. No authentication or enterprise data controls are supplied.",
        }

    @app.get("/api/demo")
    def demo():
        payload = demo_batch()
        if app.state.default_policy:
            payload["policy"] = {**payload["policy"], **app.state.default_policy}
            payload["policy"]["policy_version"] = app.state.default_policy.get(
                "policy_version", payload["policy"]["policy_version"]
            )
        return payload

    @app.post("/api/batches", status_code=201)
    async def import_scores(request: Request):
        body = await read_json(request, BatchBody)
        return persist(body.name, body.labels, body.model, body.records, body.policy)

    @app.post("/api/batches/text", status_code=201)
    async def import_text(request: Request):
        body = await read_json(request, TextBody)
        records = score_records(body.records)
        return persist(body.name, scorer.labels, scorer.metadata, records, body.policy)

    @app.post("/api/batches/csv", status_code=201)
    async def import_csv(request: Request):
        # The middleware caps Content-Length; a streamed file is read with an additional hard cap.
        form = await request.form(max_files=1, max_fields=4, max_part_size=MAX_BODY)
        upload = form.get("file")
        if not upload or not hasattr(upload, "read"):
            raise HTTPException(422, "CSV file required")
        raw = await upload.read(MAX_BODY + 1)
        await upload.close()
        if len(raw) > MAX_BODY:
            raise HTTPException(413, "CSV is larger than 5 MiB")
        try:
            text = raw.decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(text, newline=""))
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)) or "id" not in fields:
                raise ValueError("Unique column names and id are required")
            rows = []
            for row in reader:
                if None in row or len(rows) >= MAX_RECORDS:
                    raise ValueError("Malformed CSV or too many records")
                rows.append(row)
            policy = json.loads(str(form.get("policy_json", "{}")))
            if not isinstance(policy, dict):
                raise ValueError("Policy must be an object")
            score_columns = [col for col in fields if col.startswith("score::")]
            if score_columns:
                if set(fields) - {"id", "text", *score_columns}:
                    raise ValueError("Unexpected CSV columns")
                labels = [c.removeprefix("score::") for c in score_columns]
                records = [
                    {
                        "id": r["id"],
                        "text": r.get("text", "") or "",
                        "scores": {
                            label: float(r[col])
                            for label, col in zip(labels, score_columns, strict=True)
                        },
                    }
                    for r in rows
                ]
                metadata = {
                    "id": "imported-scores",
                    "version": "csv-import-v1",
                    "mode": "user_supplied_scores",
                    "notice": "Probability provenance is supplied by the user, not verified model performance.",
                }
            else:
                if set(fields) != {"id", "text"}:
                    raise ValueError("Text CSV requires exactly id,text")
                records = score_records(rows)
                labels, metadata = scorer.labels, scorer.metadata
        except (UnicodeDecodeError, ValueError, TypeError, KeyError, csv.Error) as exc:
            raise HTTPException(
                422, "Invalid UTF-8 CSV, score vocabulary or policy; no records imported"
            ) from exc
        name = str(form.get("name", "CSV batch"))
        if not 1 <= len(name) <= 200:
            raise HTTPException(422, "Batch name must contain1..200 characters")
        return persist(name, labels, metadata, records, policy)

    @app.get("/api/overview/global")
    def overview_global():
        batches = store.list_batches()
        totals = dict.fromkeys(("auto_routed", "review_queued", "pending", "reviewed", "unable"), 0)
        for entry in batches:
            counts = store.stats(entry["id"])["counts"]
            for status, value in counts.items():
                totals[status] += value
        return {
            "batch_count": len(batches),
            "records_total": sum(totals.values()),
            "counts": totals,
            "latest_batch_id": batches[0]["id"] if batches else None,
        }

    @app.get("/api/overview/batches")
    def overview_batches(limit: int = 20, offset: int = 0):
        if not 1 <= limit <= 100 or offset < 0:
            raise HTTPException(422, "Invalid pagination")
        batches = store.list_batches()
        selected = batches[offset : offset + limit]
        rows = []
        for entry in selected:
            stats = store.stats(entry["id"])
            rows.append(
                {
                    "id": entry["id"],
                    "name": entry["name"],
                    "created_at": entry["created_at"],
                    "records_total": entry["records_total"],
                    "review_capacity": stats["review_capacity"],
                    "queued": stats["queued_count"],
                    "pending": stats["pending_count"],
                    "reviewed": stats["reviewed_count"],
                    "unable": stats["unable_count"],
                    "auto": stats["auto_count"],
                }
            )
        return {"items": rows, "total": len(batches), "limit": limit, "offset": offset}

    @app.post("/api/policy/validate")
    async def validate_policy(request: Request):
        body = await read_json(request, PolicyBody)
        chosen = policy_from_dict(body.policy)
        return {
            "valid": True,
            "policy": {
                "confidence_threshold": chosen.confidence_threshold,
                "review_capacity": chosen.review_capacity,
                "audit_fraction": chosen.audit_fraction,
                "audit_seed": chosen.audit_seed,
                "policy_version": chosen.policy_version,
            },
        }

    @app.get("/api/batches")
    def batches():
        return store.list_batches()

    @app.get("/api/batches/{batch_id}")
    def batch(batch_id: str):
        return store.get_batch(batch_id)

    @app.get("/api/batches/{batch_id}/items")
    def items(
        batch_id: str, status: str | None = None, query: str = "", limit: int = 200, offset: int = 0
    ):
        if not 1 <= limit <= 200 or offset < 0 or len(query) > 500:
            raise HTTPException(422, "Invalid pagination or search query")
        return store.list_items(batch_id, status=status, query=query, limit=limit, offset=offset)

    @app.get("/api/batches/{batch_id}/items/{item_id}")
    def item(batch_id: str, item_id: str):
        return store.get_item(batch_id, item_id)

    @app.get("/api/batches/{batch_id}/next-item")
    def next_item(batch_id: str, after: str | None = None):
        candidates = store.list_items(batch_id, status="review_queued", limit=10000)["items"]
        if not candidates:
            return None
        if not after:
            return candidates[0]
        ids = [candidate["id"] for candidate in candidates]
        if after in ids:
            following = ids.index(after) + 1
            return candidates[following] if following < len(candidates) else None
        return candidates[0]

    @app.get("/api/batches/{batch_id}/stats")
    def stats(batch_id: str):
        return store.stats(batch_id)

    @app.post("/api/batches/{batch_id}/items/{item_id}/review")
    async def review(batch_id: str, item_id: str, request: Request):
        body = await read_json(request, ReviewBody)
        return store.review(batch_id, item_id, **body.model_dump())

    @app.post("/api/batches/{batch_id}/capacity")
    async def capacity(batch_id: str, request: Request):
        body = await read_json(request, CapacityBody)
        return store.add_capacity(batch_id, **body.model_dump())

    @app.get("/api/batches/{batch_id}/events")
    def events(batch_id: str):
        return store.events(batch_id)

    @app.get("/api/batches/{batch_id}/events.json")
    def events_file(batch_id: str):
        return Response(
            json.dumps(store.events(batch_id), ensure_ascii=False, allow_nan=False),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="reviewflow-events.json"'},
        )

    @app.get("/api/batches/{batch_id}/export.csv")
    def csv_export(batch_id: str):
        rows = store.export_rows(batch_id)
        fields = list(dict.fromkeys(key for row in rows for key in row))
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: csv_cell(row.get(key)) for key in fields} for row in rows)
        return Response(
            stream.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="reviewflow-decisions.csv"'},
        )

    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    return app
