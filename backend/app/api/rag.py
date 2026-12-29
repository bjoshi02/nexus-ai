from datetime import date
from typing import Annotated
from fastapi import Form
import logging
import tempfile
from pathlib import Path
import httpx
from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException
)
from openai import APIError, APITimeoutError
from backend.app.models.rag import (
    IngestionResponse,
    RAGQueryRequest,
    RAGQueryResponse
)
from backend.app.rag.rag_pipeline import (
    rag_pipeline,
    vector_store
)
from uuid import UUID
from fastapi import Query
from backend.app.models.document import (
    DocumentMetadata, TemporalMetadata,
)
logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/api/v1/rag",
    tags=["RAG"]
)
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx"}
MAX_FILE_SIZE = 10 * 1024 * 1024
@router.post(
    "/ingest",
    response_model=IngestionResponse
)
async def ingest_document(
    file: UploadFile = File(...),
    document_family: Annotated[str | None, Form()] = None,
    version: Annotated[str | None, Form()] = None,
    effective_from: Annotated[date | None, Form()] = None,
    effective_to: Annotated[date | None, Form()] = None,
):
    filename = Path(
        file.filename or "unknown"
    ).name
    extension = Path(filename).suffix.lower()
    temporary_path = None
    try:
        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type"
            )
        content = await file.read(MAX_FILE_SIZE + 1)
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="File exceeds 10 MB limit"
            )
        if not content:
            raise HTTPException(
                status_code=400,
                detail="Empty file"
            )
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False
        ) as temporary_file:
            temporary_path = Path(
                temporary_file.name
            )
            temporary_file.write(content)
        fields = {
            "document_family": document_family,
            "version": version,
            "effective_from": effective_from,
            "effective_to": effective_to,
        }
        metadata_args = {}
        if any(value is not None for value in fields.values()):
            metadata_args["temporal_metadata"] = TemporalMetadata(**fields)
        return await rag_pipeline.ingest(
            str(temporary_path),
            source_name=filename,
            **metadata_args,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
    except (
        httpx.TimeoutException,
        APITimeoutError,
        TimeoutError,
    ):
        logger.exception("Embedding request timed out")
        raise HTTPException(
            status_code=504,
            detail="Embedding service timed out",
        )
    except httpx.HTTPError:
        logger.exception("Embedding service failed")
        raise HTTPException(
            status_code=502,
            detail="Embedding service unavailable"
        )
    finally:
        if temporary_path:
            temporary_path.unlink(missing_ok=True)
        await file.close()
@router.post(
    "/query",
    response_model=RAGQueryResponse
)
async def query_documents(
    request: RAGQueryRequest
):
    try:
        return await rag_pipeline.query(
            question=request.question,
            top_k=request.top_k,
            threshold=request.similarity_threshold,
            source=request.source,
            file_id=(
                str(request.file_id)
                if request.file_id
                else None
            ),
            page_number=request.page_number
        )
    except (
        httpx.TimeoutException,
        APITimeoutError,
        TimeoutError,
    ):
        logger.exception("RAG request timed out")
        raise HTTPException(
            status_code=504,
            detail="Model request timed out",
        )
    except (httpx.HTTPError, APIError, RuntimeError):
        logger.exception("RAG generation failed")
        raise HTTPException(
            status_code=502,
            detail="Unable to complete RAG request"
        )
    except Exception:
        logger.exception("Unexpected RAG query failure")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing the RAG request",
        )
@router.get("/stats")
async def get_stats():
    return {
        "total_vectors": await vector_store.count(),
        "storage_type": "postgresql-pgvector",
        "index_type": "hnsw"
    }
@router.delete("/index")
async def clear_index():
    await vector_store.clear()
    return {
        "message": "Knowledge base cleared",
        "total_vectors": await vector_store.count()
    }
@router.get(
    "/documents",
    response_model=list[DocumentMetadata]
)
async def list_documents(
    limit: int = Query(
        default=100,
        ge=1,
        le=500
    ),
    offset: int = Query(
        default=0,
        ge=0
    )
):
    return await vector_store.list_documents(
        limit=limit,
        offset=offset
    )
@router.delete("/documents/{file_id}")
async def delete_document(
    file_id: UUID
):
    deleted = await vector_store.delete_document(
        str(file_id)
    )
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )
    return {
        "message": "Document deleted successfully",
        "document_id": str(file_id),
        "total_vectors": await vector_store.count()
    }
