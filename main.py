import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
# Support uvicorn main:app when the terminal is inside rag_project/.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_project.routers.chat import router as chat_router
from rag_project.routers.history import router as history_router

app = FastAPI()

# 允许跨域访问的前端地址
origins = [
    "http://localhost:5173"
]

# 配置跨域中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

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
