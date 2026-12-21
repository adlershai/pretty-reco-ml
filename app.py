"""HTTP entry point for pretty-reco-ml.

Binds to 127.0.0.1:8000 in production. Nginx proxies https://ai.adler-backend.com.
Reuses embeddings.worker — no vision or database logic lives here.
"""

from __future__ import annotations

import logging
import os
import secrets
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from embeddings.analyst_memory import AnalystMemoryError, AnalystMemoryIndex
from embeddings.contract import (
    AnalystMemoryReconcileAbortRequest,
    AnalystMemoryReconcileAbortResponse,
    AnalystMemoryReconcileBeginRequest,
    AnalystMemoryReconcileBeginResponse,
    AnalystMemoryReconcileCommitRequest,
    AnalystMemoryReconcileCommitResponse,
    AnalystMemoryReconcileItemsRequest,
    AnalystMemoryReconcileItemsResponse,
    AnalystMemorySearchRequest,
    AnalystMemorySearchResponse,
    AnalystMemoryStatusResponse,
    AnalystMemoryUpsertRequest,
    AnalystMemoryUpsertResponse,
    CatalogRefreshResponse,
    ToeShapeFailure,
    ToeShapeOnboardRequest,
    ToeShapeOnboardResponse,
    ToeShapeOutcome,
    EmbeddingsRequest,
    EmbeddingsResponse,
    ImageMatchDecideRequest,
    ImageMatchDecideResponse,
    ImageMatchRequest,
    ImageMatchResponse,
    QueryEmbeddingRequest,
    QueryEmbeddingResponse,
    TextEmbeddingsRequest,
    TextEmbeddingsResponse,
    PrettyMemoryQueryRequest,
    PrettyMemoryQueryResponse,
    PrettyMemoryReloadResponse,
    TextSimilarityRequest,
    TextSimilarityResponse,
)
from embeddings.query_image import QueryImageError, decode_image_base64, run_query
from embeddings.pretty_memory import PrettyMemoryStore
from embeddings.text_similarity import DEFAULT_TEXT_MODEL, TextEncoder, rank_candidates
from embeddings.vision_encoder import VisionEncoder
from embeddings.worker import DEFAULT_BATCH_SIZE, run
from embeddings.catalog_index import CatalogIndex, load_catalog_index
from embeddings.catalog_refresh import CatalogRefreshService
from embeddings.match_image import DEFAULT_TOP, decide_match, run_match
from inference.recommender import (
    MODEL_VERSION,
    ModelNotEncodableError,
    ModelNotFoundError,
    RecommenderService,
    normalize_limit,
)

logger = logging.getLogger("pretty-reco-ml.app")


def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE pairs without overwriting existing environment values."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(Path(__file__).resolve().parent / ".env")


def _expected_api_key() -> str:
    key = os.environ.get("RECO_API_KEY", "").strip()
    if not key:
        raise HTTPException(status_code=500, detail="RECO_API_KEY is not configured")
    return key


async def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    expected = _expected_api_key()
    provided = x_api_key or ""
    if len(provided) != len(expected) or not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid API key")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("loading vision encoder")
    logging.getLogger("embeddings.identify").setLevel(logging.INFO)
    logging.getLogger("embeddings.online_models").setLevel(logging.INFO)
    logging.getLogger("embeddings.watermark").setLevel(logging.INFO)
    app.state.encoder = VisionEncoder()
    logger.info("loading recommender")
    app.state.recommender = RecommenderService.load()
    app.state.text_encoder = None
    app.state.pretty_memory = None
    app.state.analyst_memory = None
    app.state.catalog = None
    app.state.load_catalog = load_catalog_index
    app.state.catalog_refresh = CatalogRefreshService(
        loader=lambda: load_catalog_index(refresh=True),
        get_current=lambda: getattr(app.state, "catalog", None),
        activate=lambda index: setattr(app.state, "catalog", index),
    )
    yield


app = FastAPI(title="pretty-reco-ml", lifespan=lifespan)
_TEXT_ENCODER_LOCK = threading.Lock()
_ANALYST_MEMORY_LOCK = threading.Lock()


def _catalog(request: Request) -> CatalogIndex:
    catalog: CatalogIndex | None = getattr(request.app.state, "catalog", None)
    if catalog is not None:
        return catalog
    loader = getattr(request.app.state, "load_catalog", None)
    if loader is None:
        raise HTTPException(status_code=503, detail="catalog is not loaded")
    try:
        catalog = loader()
    except Exception:
        logger.exception("catalog load failure")
        raise HTTPException(status_code=503, detail="catalog is not loaded") from None
    request.app.state.catalog = catalog
    return catalog


def _recommender(request: Request) -> RecommenderService:
    recommender: RecommenderService | None = getattr(request.app.state, "recommender", None)
    if recommender is None:
        raise HTTPException(status_code=503, detail="recommender is not loaded")
    return recommender


def _text_encoder(
    request: Request,
    _: None = Depends(require_api_key),
) -> TextEncoder:
    encoder: TextEncoder | None = getattr(request.app.state, "text_encoder", None)
    if encoder is not None:
        return encoder
    with _TEXT_ENCODER_LOCK:
        encoder = getattr(request.app.state, "text_encoder", None)
        if encoder is not None:
            return encoder
        try:
            encoder = TextEncoder()
        except Exception:
            logger.exception("text encoder load failure")
            raise HTTPException(status_code=503, detail="text encoder is not loaded") from None
        request.app.state.text_encoder = encoder
        return encoder


def _analyst_memory(
    request: Request,
    encoder: TextEncoder = Depends(_text_encoder),
) -> AnalystMemoryIndex:
    store: AnalystMemoryIndex | None = getattr(request.app.state, "analyst_memory", None)
    if store is not None and store.encoder is encoder:
        return store
    with _ANALYST_MEMORY_LOCK:
        store = getattr(request.app.state, "analyst_memory", None)
        if store is not None and store.encoder is encoder:
            return store
        previous = store
        try:
            store = AnalystMemoryIndex(os.environ.get("ANALYST_MEMORY_INDEX_DIR"), encoder)
        except Exception:
            logger.exception("analyst memory index open failure")
            raise HTTPException(status_code=503, detail="analyst memory index is not available") from None
        if previous is not None:
            try:
                previous.close()
            except Exception:
                logger.exception("analyst memory index close failure")
        request.app.state.analyst_memory = store
        return store


def _analyst_memory_call(fn: Any) -> Any:
    try:
        return fn()
    except AnalystMemoryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.code) from None
    except HTTPException:
        raise
    except Exception:
        logger.exception("analyst memory failure")
        raise HTTPException(status_code=500, detail="analyst memory failure") from None


def _pretty_memory(
    request: Request,
    encoder: TextEncoder = Depends(_text_encoder),
) -> PrettyMemoryStore:
    store: PrettyMemoryStore | None = getattr(request.app.state, "pretty_memory", None)
    if store is None or store.encoder is not encoder:
        store = PrettyMemoryStore(os.environ.get("PRETTY_MEMORY_SNAPSHOT_DIR"), encoder)
        request.app.state.pretty_memory = store
    return store


def _search_pretty_memory(
    payload: PrettyMemoryQueryRequest,
    store: PrettyMemoryStore,
    encoder: TextEncoder,
    mode: str,
) -> PrettyMemoryQueryResponse:
    index = store.index()
    if index is None:
        raise HTTPException(status_code=503, detail="snapshot_not_loaded")
    query_vector = encoder.encode([payload.query_text], prefix="query")[0]
    results = index.search(
        mode,  # type: ignore[arg-type]
        query_vector,
        role_id=payload.role_id,
        top_k=payload.top_k,
        exclude_wa_ids=payload.exclude_wa_ids,
        exclude_conversation_ids=payload.exclude_conversation_ids,
        exclude_case_keys=payload.exclude_case_keys,
        exclude_ticket_ids=payload.exclude_ticket_ids,
    )
    return PrettyMemoryQueryResponse(
        snapshot_version=index.snapshot_version,
        embedding_model=index.embedding_model or encoder.model_name,
        results=results,
    )


@app.exception_handler(RequestValidationError)
async def invalid_payload(_request: Request, _exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": "invalid request/payload"})


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    recommender: RecommenderService | None = getattr(request.app.state, "recommender", None)
    payload: dict[str, Any] = {
        "status": "ok",
        "text_embedding_model": DEFAULT_TEXT_MODEL,
    }
    if recommender is not None:
        payload["model"] = MODEL_VERSION
        payload["dimension"] = recommender.dimension
    return payload


@app.exception_handler(ModelNotFoundError)
async def model_not_found(_request: Request, exc: ModelNotFoundError) -> JSONResponse:
    model = str(exc.args[0]) if exc.args else ""
    return JSONResponse(status_code=404, content={"error": "model_not_found", "model": model})


@app.exception_handler(ModelNotEncodableError)
async def model_not_encodable(_request: Request, exc: ModelNotEncodableError) -> JSONResponse:
    model = str(exc.args[0]) if exc.args else ""
    return JSONResponse(status_code=422, content={"error": "model_not_encodable", "model": model})


@app.get("/recommend/customers/{model}")
def recommend_customers(
    model: str,
    limit: int | None = Query(default=None),
    recommender: RecommenderService = Depends(_recommender),
) -> list[dict[str, Any]]:
    try:
        effective_limit = normalize_limit(limit)
    except ValueError:
        raise HTTPException(status_code=400, detail="limit must be >= 1") from None
    return recommender.recommend(model, limit=effective_limit)


@app.post("/embeddings/models", response_model=EmbeddingsResponse)
def embeddings_models(
    payload: EmbeddingsRequest,
    request: Request,
    _: None = Depends(require_api_key),
) -> EmbeddingsResponse:
    batch_size = int(os.environ.get("EMBEDDING_BATCH_SIZE", str(DEFAULT_BATCH_SIZE)))
    if batch_size < 1:
        raise HTTPException(status_code=500, detail="EMBEDDING_BATCH_SIZE must be >= 1")

    encoder: VisionEncoder = request.app.state.encoder
    try:
        raw = run(payload.model_dump(exclude_none=True), encoder, batch_size)
        return EmbeddingsResponse.model_validate(raw)
    except HTTPException:
        raise
    except Exception:
        logger.exception("encoder/service-level failure")
        raise HTTPException(status_code=500, detail="encoder/service-level failure") from None


@app.post("/embeddings/query", response_model=QueryEmbeddingResponse)
def embeddings_query(
    payload: QueryEmbeddingRequest,
    request: Request,
    _: None = Depends(require_api_key),
) -> QueryEmbeddingResponse:
    encoder: VisionEncoder = request.app.state.encoder
    try:
        image_bytes = decode_image_base64(payload.image_base64)
        raw = run_query(image_bytes, encoder)
        return QueryEmbeddingResponse.model_validate(raw)
    except QueryImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc) or "INVALID_IMAGE") from None
    except ValueError as exc:
        if str(exc) == "INVALID_IMAGE":
            raise HTTPException(status_code=400, detail="INVALID_IMAGE") from None
        logger.exception("query image failure")
        raise HTTPException(status_code=500, detail="encoder/service-level failure") from None
    except HTTPException:
        raise
    except Exception:
        logger.exception("encoder/service-level failure")
        raise HTTPException(status_code=500, detail="encoder/service-level failure") from None


@app.post("/match/image", response_model=ImageMatchResponse)
def match_image_endpoint(
    payload: ImageMatchRequest,
    request: Request,
    _: None = Depends(require_api_key),
) -> ImageMatchResponse:
    encoder: VisionEncoder = request.app.state.encoder
    catalog = _catalog(request)
    top = int(payload.top) if payload.top is not None else DEFAULT_TOP
    try:
        image_bytes = decode_image_base64(payload.image_base64)
        raw = run_match(
            image_bytes,
            encoder,
            catalog,
            top=top,
            verify_top=payload.verify_top,
        )
        return ImageMatchResponse.model_validate(raw)
    except QueryImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc) or "INVALID_IMAGE") from None
    except ValueError as exc:
        if str(exc) == "INVALID_IMAGE":
            raise HTTPException(status_code=400, detail="INVALID_IMAGE") from None
        logger.exception("image match failure")
        raise HTTPException(status_code=500, detail="encoder/service-level failure") from None
    except HTTPException:
        raise
    except Exception:
        logger.exception("image match failure")
        raise HTTPException(status_code=500, detail="encoder/service-level failure") from None


@app.post("/match/image/decide", response_model=ImageMatchDecideResponse)
def match_image_decide(
    payload: ImageMatchDecideRequest,
    _: None = Depends(require_api_key),
) -> ImageMatchDecideResponse:
    try:
        candidates = [item.model_dump() for item in payload.candidates]
        raw = decide_match(payload.openai_output, candidates)
        return ImageMatchDecideResponse.model_validate(raw)
    except HTTPException:
        raise
    except Exception:
        logger.exception("image match decide failure")
        raise HTTPException(status_code=500, detail="encoder/service-level failure") from None


@app.post("/embeddings/text", response_model=TextEmbeddingsResponse)
def embeddings_text(
    payload: TextEmbeddingsRequest,
    encoder: TextEncoder = Depends(_text_encoder),
) -> TextEmbeddingsResponse:
    try:
        vectors = encoder.encode(payload.texts, prefix="passage")
        return TextEmbeddingsResponse(
            embedding_model=encoder.model_name,
            embedding_dimension=int(vectors.shape[1]),
            results=[
                {"index": index, "embedding": vector.tolist()}
                for index, vector in enumerate(vectors)
            ],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except HTTPException:
        raise
    except Exception:
        logger.exception("text embedding failure")
        raise HTTPException(status_code=500, detail="text encoder/service-level failure") from None


@app.post("/similarity/text", response_model=TextSimilarityResponse)
def similarity_text(
    payload: TextSimilarityRequest,
    encoder: TextEncoder = Depends(_text_encoder),
) -> TextSimilarityResponse:
    try:
        query_vector = encoder.encode([payload.query_text], prefix="query")[0].tolist()
        ranked = rank_candidates(
            query_vector,
            [candidate.model_dump() for candidate in payload.candidates],
            payload.top,
        )
        return TextSimilarityResponse(
            embedding_model=encoder.model_name,
            embedding_dimension=len(query_vector),
            results=ranked,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except HTTPException:
        raise
    except Exception:
        logger.exception("text similarity failure")
        raise HTTPException(status_code=500, detail="text encoder/service-level failure") from None


@app.post("/analyst-memory/upsert", response_model=AnalystMemoryUpsertResponse)
def analyst_memory_upsert(
    payload: AnalystMemoryUpsertRequest,
    store: AnalystMemoryIndex = Depends(_analyst_memory),
) -> AnalystMemoryUpsertResponse:
    body = _analyst_memory_call(
        lambda: store.upsert(payload.app_key, payload.worker_key, [item.model_dump() for item in payload.items])
    )
    return AnalystMemoryUpsertResponse.model_validate(body)


@app.post("/analyst-memory/search", response_model=AnalystMemorySearchResponse)
def analyst_memory_search(
    payload: AnalystMemorySearchRequest,
    store: AnalystMemoryIndex = Depends(_analyst_memory),
) -> AnalystMemorySearchResponse:
    body = _analyst_memory_call(
        lambda: store.search(
            payload.app_key,
            payload.worker_key,
            payload.query_text,
            payload.top_k,
            payload.status,
        )
    )
    return AnalystMemorySearchResponse.model_validate(body)


@app.get("/analyst-memory/status", response_model=AnalystMemoryStatusResponse)
def analyst_memory_status(
    store: AnalystMemoryIndex = Depends(_analyst_memory),
    app_key: str | None = Query(default=None),
    worker_key: str | None = Query(default=None),
) -> AnalystMemoryStatusResponse:
    body = _analyst_memory_call(lambda: store.status(app_key, worker_key))
    return AnalystMemoryStatusResponse.model_validate(body)


@app.post("/analyst-memory/reconcile/begin", response_model=AnalystMemoryReconcileBeginResponse)
def analyst_memory_reconcile_begin(
    payload: AnalystMemoryReconcileBeginRequest,
    store: AnalystMemoryIndex = Depends(_analyst_memory),
) -> AnalystMemoryReconcileBeginResponse:
    body = _analyst_memory_call(lambda: store.begin_reconcile(payload.app_key, payload.worker_key))
    return AnalystMemoryReconcileBeginResponse.model_validate(body)


@app.post("/analyst-memory/reconcile/items", response_model=AnalystMemoryReconcileItemsResponse)
def analyst_memory_reconcile_items(
    payload: AnalystMemoryReconcileItemsRequest,
    store: AnalystMemoryIndex = Depends(_analyst_memory),
) -> AnalystMemoryReconcileItemsResponse:
    body = _analyst_memory_call(lambda: store.stage_reconcile(payload.reconcile_id, [item.model_dump() for item in payload.items]))
    return AnalystMemoryReconcileItemsResponse.model_validate(body)


@app.post("/analyst-memory/reconcile/commit", response_model=AnalystMemoryReconcileCommitResponse)
def analyst_memory_reconcile_commit(
    payload: AnalystMemoryReconcileCommitRequest,
    store: AnalystMemoryIndex = Depends(_analyst_memory),
) -> AnalystMemoryReconcileCommitResponse:
    body = _analyst_memory_call(lambda: store.commit_reconcile(payload.reconcile_id, payload.expected_count))
    return AnalystMemoryReconcileCommitResponse.model_validate(body)


@app.post("/analyst-memory/reconcile/abort", response_model=AnalystMemoryReconcileAbortResponse)
def analyst_memory_reconcile_abort(
    payload: AnalystMemoryReconcileAbortRequest,
    store: AnalystMemoryIndex = Depends(_analyst_memory),
) -> AnalystMemoryReconcileAbortResponse:
    body = _analyst_memory_call(lambda: store.abort_reconcile(payload.reconcile_id))
    return AnalystMemoryReconcileAbortResponse.model_validate(body)


def _catalog_refresh_service(request: Request) -> CatalogRefreshService:
    service: CatalogRefreshService | None = getattr(request.app.state, "catalog_refresh", None)
    if service is None:
        raise HTTPException(status_code=503, detail="catalog refresh is not available")
    return service


@app.get("/catalog/refresh", response_model=CatalogRefreshResponse)
def catalog_refresh_status(
    service: CatalogRefreshService = Depends(_catalog_refresh_service),
    _: None = Depends(require_api_key),
) -> CatalogRefreshResponse:
    return CatalogRefreshResponse.model_validate(service.status())


@app.post("/catalog/refresh", response_model=CatalogRefreshResponse)
def catalog_refresh(
    service: CatalogRefreshService = Depends(_catalog_refresh_service),
    _: None = Depends(require_api_key),
) -> CatalogRefreshResponse | JSONResponse:
    payload = service.refresh()
    if payload.get("status") == "ready":
        return CatalogRefreshResponse.model_validate(payload)
    return JSONResponse(status_code=503, content=payload)


@app.post("/catalog/toe-shape", response_model=ToeShapeOnboardResponse)
def catalog_toe_shape(
    payload: ToeShapeOnboardRequest,
    _: None = Depends(require_api_key),
) -> ToeShapeOnboardResponse:
    """Classify toe shape after catalog images exist. Uses the backfill skip rules."""
    from data.backfill_toe_shape import classify_onboarded
    from embeddings.toe_shape import INCOMPLETE_OUTCOMES

    report = classify_onboarded(payload.models)
    failures = [ToeShapeFailure.model_validate(item) for item in (report.get("failures") or [])]
    outcomes = [ToeShapeOutcome.model_validate(item) for item in (report.get("outcomes") or [])]
    incomplete = any(item.outcome in INCOMPLETE_OUTCOMES for item in outcomes) or bool(failures)
    return ToeShapeOnboardResponse(
        ok=not incomplete,
        models=len(outcomes) or int(report.get("models") or 0),
        counts={str(key): int(value) for key, value in dict(report.get("counts") or {}).items()},
        failures=failures,
        outcomes=outcomes,
    )


@app.post("/memory/reload", response_model=PrettyMemoryReloadResponse)
def memory_reload(
    store: PrettyMemoryStore = Depends(_pretty_memory),
    encoder: TextEncoder = Depends(_text_encoder),
) -> PrettyMemoryReloadResponse:
    try:
        result = store.reload()
        index = result.get("index")
        if index is None:
            raise HTTPException(status_code=503, detail="snapshot_not_loaded")
        return PrettyMemoryReloadResponse(
            ok=bool(result.get("ok")),
            snapshot_loaded=True,
            kept_previous=bool(result.get("kept_previous")),
            snapshot_version=index.snapshot_version,
            embedding_model=index.embedding_model or encoder.model_name,
            count=len(index.records),
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("pretty memory reload failure")
        raise HTTPException(status_code=500, detail="pretty memory reload failure") from None


@app.post("/memory/recognize", response_model=PrettyMemoryQueryResponse)
def memory_recognize(
    payload: PrettyMemoryQueryRequest,
    store: PrettyMemoryStore = Depends(_pretty_memory),
    encoder: TextEncoder = Depends(_text_encoder),
) -> PrettyMemoryQueryResponse:
    try:
        return _search_pretty_memory(payload, store, encoder, "recognition")
    except HTTPException:
        raise
    except Exception:
        logger.exception("pretty memory recognize failure")
        raise HTTPException(status_code=500, detail="pretty memory retrieve failure") from None


@app.post("/memory/similar", response_model=PrettyMemoryQueryResponse)
def memory_similar(
    payload: PrettyMemoryQueryRequest,
    store: PrettyMemoryStore = Depends(_pretty_memory),
    encoder: TextEncoder = Depends(_text_encoder),
) -> PrettyMemoryQueryResponse:
    try:
        return _search_pretty_memory(payload, store, encoder, "case")
    except HTTPException:
        raise
    except Exception:
        logger.exception("pretty memory similar failure")
        raise HTTPException(status_code=500, detail="pretty memory retrieve failure") from None
