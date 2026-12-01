"""Run with: python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000."""
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.predictor import Predictor
from serving.schemas import PredictRequest, PredictResponse

logging.basicConfig(level=logging.INFO, format="%(message)s")
LOGGER = logging.getLogger("credit_risk")
DEFAULT_ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "model.joblib"


def create_app(artifact_path: str | Path | None = None) -> FastAPI:
    path = Path(artifact_path or os.environ.get("MODEL_PATH", DEFAULT_ARTIFACT))

    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = None
        try:
            app.state.predictor = Predictor(path)
        except Exception as exc:
            # Keep liveness available; readiness and scoring explicitly fail.
            LOGGER.error(json.dumps({"event": "model_load_failed", "error_type": type(exc).__name__}))
        yield
        app.state.predictor = None

    application = FastAPI(title="Payment Risk Review API", version="1.0.0", lifespan=lifespan)

    @application.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Do not echo financial input values. Removing input/ctx also makes
        # nonstandard JSON NaN/Infinity safely serializable as a 422 response.
        details = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    @application.middleware("http")
    async def request_metrics(request: Request, call_next):
        start = perf_counter()
        request_id = uuid4().hex
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            predictor = getattr(request.app.state, "predictor", None)
            LOGGER.info(json.dumps({"event": "request", "request_id": request_id,
                                   "path": request.url.path, "status": status,
                                   "latency_ms": round((perf_counter() - start) * 1000, 4),
                                   "model_version": predictor.model_version if predictor else None}))

    @application.get("/health")
    def health():
        return {"status": "alive"}

    @application.get("/ready")
    def ready(request: Request):
        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(status_code=503, detail={"code": "MODEL_UNAVAILABLE", "action": "defer_for_manual_review"})
        return {"status": "ready", "model_version": predictor.model_version}

    @application.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request):
        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(status_code=503, detail={"code": "MODEL_UNAVAILABLE", "action": "defer_for_manual_review"})
        try:
            return predictor.predict(payload)
        except Exception as exc:
            LOGGER.error(json.dumps({"event": "scoring_failed", "error_type": type(exc).__name__,
                                     "model_version": predictor.model_version}))
            raise HTTPException(status_code=500, detail={"code": "SCORING_FAILED", "action": "defer_for_manual_review"}) from exc

    return application


app = create_app()
