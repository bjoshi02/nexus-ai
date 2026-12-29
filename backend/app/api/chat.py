import httpx
import logging

from fastapi import APIRouter, HTTPException
from openai import APIError, APITimeoutError

from backend.app.models.chat import ChatRequest, ChatResponse
from backend.app.services.llm_service import llm_service


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1",
    tags=["Chat"]
)


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):

    try:

        response = await llm_service.generate_response(
            request.message
        )

        if not response:
            raise HTTPException(
                status_code=502,
                detail="LLM returned an empty response"
            )

        return ChatResponse(
            response=response,
            model=llm_service.model,
            provider=llm_service.provider
        )

    except (
        httpx.TimeoutException,
        APITimeoutError,
        TimeoutError,
    ):
        logger.exception("LLM request timed out")
        raise HTTPException(
            status_code=504,
            detail="LLM request timed out",
        )

    except (httpx.HTTPError, APIError):
        logger.exception("LLM provider request failed")
        raise HTTPException(
            status_code=502,
            detail="Unable to communicate with LLM provider",
        )

    except APIError:

        logger.exception("LLM provider request failed")

        raise HTTPException(
            status_code=502,
            detail="Unable to communicate with LLM provider"
        )
