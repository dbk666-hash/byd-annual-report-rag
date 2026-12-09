import sys
from pathlib import Path

from fastapi import FastAPI

# Support uvicorn main:app when the terminal is inside rag_project/.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_project.routers.chat import router as chat_router
from rag_project.routers.history import router as history_router

app = FastAPI()

app.include_router(
    chat_router,
    prefix="/api",
    tags=["chat"]
)

app.include_router(
    history_router,
    prefix="/api",
    tags =["聊天记录"]
)
