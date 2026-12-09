from fastapi import APIRouter,Depends,HTTPException
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool
from rag_project.schemas.chat import ChatRequest
from rag_project.services.chat_service import ChatService
from rag_project.retrieval.pipeline import rag_chain,rewrite_chain
from rag_project.routers.history import get_history_service
from rag_project.services.history_service import HistoryService


router = APIRouter()
def get_chat_service():
    chat_service = ChatService(rag_chain,rewrite_chain)
    return chat_service


@router.post(
    "/chat/stream",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/plain": {"schema": {"type": "string"}}}}},
)
async def chat_stream(
    request:ChatRequest,
    history_service:HistoryService = Depends(get_history_service),
    chat_service:ChatService = Depends(get_chat_service),
):
    try:
        chat_history = await run_in_threadpool(history_service.get_chat_history, request.session_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc

    async def generate():
        chunks = []
        try:
            async for chunk in chat_service.astream(request.question, chat_history):
                if chunk:
                    chunks.append(chunk)
                    yield chunk
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e)) from e
        if chunks:
            await run_in_threadpool(
                history_service.save_round, request.session_id, request.question, "".join(chunks)
            )

    return StreamingResponse(generate(), media_type="text/plain")
