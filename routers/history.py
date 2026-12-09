from fastapi import APIRouter,Depends,HTTPException
from sqlalchemy.orm import Session
from rag_project.database.database import get_session
from rag_project.services.history_service import HistoryService
from rag_project.repositories.chat_repository import ChatRepository
from fastapi import Query as FastAPIQuery
from rag_project.schemas.history import SessionCreate,SessionResponse,MessageResponse,MessagePageResponse
router = APIRouter()




def get_history_service(session: Session = Depends(get_session)) -> HistoryService:
    repository = ChatRepository(session)
    service = HistoryService(repository)
    return service



@router.post("/sessions",response_model=SessionCreate)
def create_session(
    title:str,
    service: HistoryService = Depends(get_history_service),
):
    result = service.create_session(title = title)
    return result

@router.get("/sessions",response_model=list[SessionResponse])
def get_all_sessions(
    service: HistoryService = Depends(get_history_service),
):
    result = service.get_all_sessions()
    return result


@router.get("/sessions/{session_id}",response_model=SessionResponse)
def get_session(
    session_id:int,
    service: HistoryService = Depends(get_history_service),
):
    result = service.get_session(session_id = session_id)
    if result is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return result




@router.get("/sessions/{session_id}/messages",
            response_model=MessagePageResponse,)
def get_chat_messages(
        session_id:int,
        order:str ="asc",
        page:int = FastAPIQuery(default=1,ge=1),
        page_size:int = FastAPIQuery(default=10,ge=1,le=100),
        service:HistoryService = Depends(get_history_service),
):
    try:
        result = service.get_messages(
            session_id=session_id,
            order=order,
            page=page,
            page_size=page_size)
        return result
    except LookupError as e:

        raise HTTPException(status_code=404,detail=str(e))
