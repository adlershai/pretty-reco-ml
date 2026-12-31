"""HTTP request/response models for POST /embeddings/models.

Node supplies model identity and explicit image URLs. Python returns embeddings
and per-image errors. This module does not access any database.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelImages(BaseModel):
    """Optional packshot URLs. Missing views are skipped, not fatal."""

    model_config = ConfigDict(extra="ignore")

    main: str | None = None
    pers: str | None = None
    side: str | None = None


class ModelEmbeddingInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model_id: int | str
    model: str
    images: ModelImages


class EmbeddingsRequest(BaseModel):
    models: list[ModelEmbeddingInput]


class EmbeddingResult(BaseModel):
    model_id: Any
    model: str
    image_type: str
    embedding_model: str
    embedding_dimension: int
    embedding: list[float]
    image_hash: str = Field(min_length=64, max_length=64)


class EmbeddingError(BaseModel):
    model_id: Any = None
    model: str | None = None
    image_type: str | None = None
    error: str


class EmbeddingsResponse(BaseModel):
    results: list[EmbeddingResult]
    errors: list[EmbeddingError]


class QueryEmbeddingRequest(BaseModel):
    image_base64: str = Field(min_length=8)


class QueryEmbeddingResponse(BaseModel):
    embedding: list[float]
    embedding_model: str
    embedding_dimension: int
    relevance: Literal["footwear", "irrelevant"]
    scores: dict[str, float]


class ImageMatchRequest(BaseModel):
    image_base64: str = Field(min_length=8)
    top: int | None = Field(default=None, ge=1, le=50)
    verify_top: int | None = Field(default=None, ge=1, le=50)


class ImageMatchCandidate(BaseModel):
    model: str
    score: float | None = None
    best_image_type: str | None = None
    model_id: int | None = None


class OrderExtract(BaseModel):
    order_number: str | None = None
    model: str | None = None
    size: str | None = None


class DeliveryExtract(BaseModel):
    tracking_number: str | None = None
    status: str | None = None


class ImageMatchPreprocessing(BaseModel):
    shoe_isolated: bool
    crop: list[int]
    reason: str
    image_size: list[int]
    crop_jpeg_base64: str | None = None


class WatermarkRead(BaseModel):
    version: str = "v1"
    model_id: int | None = None
    z: float | None = None
    margin: float | None = None
    model: str | None = None
    score: float | None = None
    gap: float | None = None
    char_gap: float | None = None
    runner_up: str | None = None
    accepted: bool = False
    reason: str = ""
    target: str = ""
    min_score: float = 0.40
    min_gap: float = 0.003
    min_char_gap: float = 0.02


class ImageMatchResponse(BaseModel):
    status: Literal[
        "needs_verification",
        "irrelevant",
        "match",
        "uncertain",
        "order",
        "delivery_notice",
        "garbage",
    ]
    match: ImageMatchCandidate | None = None
    candidates: list[ImageMatchCandidate]
    preprocessing: ImageMatchPreprocessing
    verifier: dict[str, Any] | None = None
    relevance: Literal["footwear", "irrelevant"]
    scores: dict[str, float]
    embedding_model: str
    image_kind: Literal["shoe", "order", "delivery_notice", "garbage", "unknown"] = "shoe"
    unknown_fallback: bool = False
    order: OrderExtract | None = None
    delivery: DeliveryExtract | None = None
    watermark: WatermarkRead | None = None


class ImageMatchDecideRequest(BaseModel):
    candidates: list[ImageMatchCandidate]
    openai_output: Any
    verify_top: int | None = Field(default=None, ge=1, le=50)


class ImageMatchDecideResponse(BaseModel):
    status: Literal["match", "uncertain"]
    match: ImageMatchCandidate | None = None
    confidence: float | None = None
    reason: str
    verification: list[dict[str, Any]]
    candidates: list[ImageMatchCandidate]


class TextEmbeddingsRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)


class TextEmbeddingItem(BaseModel):
    index: int
    embedding: list[float]


class TextEmbeddingsResponse(BaseModel):
    embedding_model: str
    embedding_dimension: int
    results: list[TextEmbeddingItem]


class TextSimilarityCandidate(BaseModel):
    id: str
    embedding: list[float] = Field(min_length=1)


class TextSimilarityRequest(BaseModel):
    query_text: str = Field(min_length=1)
    candidates: list[TextSimilarityCandidate] = Field(min_length=1, max_length=5000)
    top: int = Field(default=5, ge=1, le=100)


class TextSimilarityResult(BaseModel):
    id: str
    rank: int = Field(ge=1)
    score: float


class TextSimilarityResponse(BaseModel):
    embedding_model: str
    embedding_dimension: int
    results: list[TextSimilarityResult]


class PrettyMemoryQueryRequest(BaseModel):
    query_text: str = Field(min_length=1)
    role_id: str = "customer_success"
    top_k: int = Field(default=5, ge=1, le=50)
    exclude_wa_ids: list[str] = Field(default_factory=list)
    exclude_conversation_ids: list[str] = Field(default_factory=list)
    exclude_case_keys: list[str] = Field(default_factory=list)
    exclude_ticket_ids: list[str] = Field(default_factory=list)


class PrettyMemoryHit(BaseModel):
    case_key: str
    ticket_id: str = ""
    rank: int
    score: float
    review_status: str = "unreviewed"
    case_type: str = ""
    case_summary: str = ""
    handling_summary: str = ""
    outcome_summary: str = ""
    learning_summary: str = ""
    manager_feedback: str = ""
    recognition_text: str = ""
    case_text: str = ""
    representation: str


class PrettyMemoryQueryResponse(BaseModel):
    ok: bool = True
    snapshot_loaded: bool = True
    snapshot_version: str = ""
    embedding_model: str = ""
    results: list[PrettyMemoryHit]


class PrettyMemoryReloadResponse(BaseModel):
    ok: bool = True
    snapshot_loaded: bool = False
    kept_previous: bool = False
    snapshot_version: str = ""
    embedding_model: str = ""
    count: int = 0


class CatalogRefreshResponse(BaseModel):
    ok: bool = True
    job_id: str = ""
    status: Literal["idle", "running", "ready", "failed"] = "idle"
    coalesced: bool = False
    kept_previous: bool = False
    built_at: str | None = None
    image_count: int = 0
    model_count: int = 0
    error: str | None = None


class ToeShapeOnboardRequest(BaseModel):
    """Model codes whose catalog images were just stored."""

    models: list[str] = Field(min_length=1, max_length=40)


class ToeShapeFailure(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model_id: int | None = None
    model: str = ""
    error: str = ""


class ToeShapeOutcome(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = ""
    model_id: int | None = None
    outcome: str = ""
    error: str = ""


class ToeShapeOnboardResponse(BaseModel):
    ok: bool = True
    models: int = 0
    counts: dict[str, int] = Field(default_factory=dict)
    failures: list[ToeShapeFailure] = Field(default_factory=list)
    outcomes: list[ToeShapeOutcome] = Field(default_factory=list)


class AnalystMemoryItem(BaseModel):
    memory_id: str = Field(min_length=1, max_length=128)
    version: int = Field(ge=1, le=1_000_000)
    text: str = Field(min_length=1, max_length=4000)
    status: str = Field(min_length=1, max_length=32)
    first_seen: str | None = None
    last_seen: str | None = None


class AnalystMemoryUpsertRequest(BaseModel):
    app_key: str = Field(min_length=1, max_length=64)
    worker_key: str = Field(min_length=1, max_length=64)
    items: list[AnalystMemoryItem] = Field(min_length=1, max_length=200)


class AnalystMemoryUpsertResult(BaseModel):
    memory_id: str
    version: int
    indexed_version: int | None = None
    action: Literal["created", "updated", "metadata", "unchanged", "rejected_stale", "rejected_conflict"]
    encoded: bool


class AnalystMemoryUpsertResponse(BaseModel):
    embedding_model: str
    embedding_dimension: int
    input_truncation: str = "e5_max_512_tokens"
    results: list[AnalystMemoryUpsertResult]


class AnalystMemorySearchRequest(BaseModel):
    app_key: str = Field(min_length=1, max_length=64)
    worker_key: str = Field(min_length=1, max_length=64)
    query_text: str = Field(min_length=1)
    top_k: int = Field(default=10, ge=1, le=100)
    status: str | None = None


class AnalystMemoryHit(BaseModel):
    memory_id: str
    version: int
    status: str
    rank: int = Field(ge=1)
    score: float


class AnalystMemorySearchResponse(BaseModel):
    embedding_model: str
    embedding_dimension: int
    app_key: str
    worker_key: str
    indexed: int
    searched: int
    input_truncation: str = "e5_max_512_tokens"
    score_kind: Literal["cosine_similarity"] = "cosine_similarity"
    results: list[AnalystMemoryHit]


class AnalystMemoryNamespaceStatus(BaseModel):
    app_key: str
    worker_key: str
    count: int
    by_status: dict[str, int]
    embedding_model: str
    embedding_dimension: int
    model_compatible: bool


class AnalystMemoryStatusResponse(BaseModel):
    embedding_model: str
    namespaces: list[AnalystMemoryNamespaceStatus]
    open_reconciles: int


class AnalystMemoryReconcileBeginRequest(BaseModel):
    app_key: str = Field(min_length=1, max_length=64)
    worker_key: str = Field(min_length=1, max_length=64)


class AnalystMemoryReconcileBeginResponse(BaseModel):
    reconcile_id: str
    app_key: str
    worker_key: str


class AnalystMemoryReconcileItemsRequest(BaseModel):
    reconcile_id: str = Field(min_length=1)
    items: list[AnalystMemoryItem] = Field(min_length=1, max_length=200)


class AnalystMemoryReconcileItemsResponse(BaseModel):
    reconcile_id: str
    staged: int


class AnalystMemoryReconcileCommitRequest(BaseModel):
    reconcile_id: str = Field(min_length=1)
    expected_count: int = Field(ge=0)


class AnalystMemoryReconcileCommitResponse(BaseModel):
    reconcile_id: str
    app_key: str
    worker_key: str
    indexed: int
    encoded: int
    reused: int
    removed: int
    embedding_model: str
    embedding_dimension: int


class AnalystMemoryReconcileAbortRequest(BaseModel):
    reconcile_id: str = Field(min_length=1)


class AnalystMemoryReconcileAbortResponse(BaseModel):
    reconcile_id: str
    aborted: bool = True
