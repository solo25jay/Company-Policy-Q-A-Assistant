"""Start the local Company Policy Q&A API with python server.py."""

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.routing import Route

from src.rag import Assistant
from src.reranker import Reranker


def error(status, message):
    return JSONResponse({"error": message}, status_code=status)


def create_app(ask=None, timeout=55):
    @asynccontextmanager
    async def lifespan(app):
        if ask is not None:
            app.state.ask = ask
            yield
            return
        url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/"
        async with httpx.AsyncClient(
            base_url=url, timeout=120, trust_env=False
        ) as client:
            assistant = Assistant(client, Reranker())
            await assistant.warm()
            app.state.ask = assistant.ask
            yield

    async def health(request):
        return JSONResponse({"status": "ok"})

    async def handle(request):
        if (
            request.headers.get("content-type", "").partition(";")[0].strip().lower()
            != "application/json"
        ):
            return error(415, "Use application/json")
        try:
            async with asyncio.timeout(timeout):
                body = bytearray()
                async for chunk in request.stream():
                    if len(body) + len(chunk) > 16384:
                        return error(413, "Request too large")
                    body.extend(chunk)
                try:
                    data = json.loads(body.decode("utf-8"))
                except (ValueError, UnicodeError, RecursionError):
                    return error(400, "Invalid JSON")
                question = data.get("question") if isinstance(data, dict) else None
                if (
                    not isinstance(question, str)
                    or not question.strip()
                    or len(question) > 1000
                ):
                    return error(422, "question must be a string of 1–1000 characters")
                try:
                    question.encode("utf-8")
                except UnicodeEncodeError:
                    return error(422, "question must contain valid Unicode text")
                return JSONResponse(await request.app.state.ask(question))
        except TimeoutError:
            return error(500, "Request timed out")
        except Exception as exc:  # noqa: BLE001 -- every provider failure must produce a JSON 500
            logging.getLogger(__name__).warning(
                "Policy request failed (%s)", type(exc).__name__
            )
            return error(500, "Unable to generate a verified policy answer")

    async def http_error(request, exc):
        return error(exc.status_code, str(exc.detail))

    return Starlette(
        routes=[Route("/health", health), Route("/ask", handle, methods=["POST"])],
        lifespan=lifespan,
        exception_handlers={HTTPException: http_error},
    )


if __name__ == "__main__":
    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
