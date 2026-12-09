from datetime import datetime
from pydantic import BaseModel, ConfigDict


class SessionCreate(BaseModel):
    session_id: int
    title: str

class SessionResponse(BaseModel):
    id : int
    title : str
    created_at : datetime

    model_config = ConfigDict(from_attributes=True)




class MessageResponse(BaseModel):
    id: int
    session_id: int
    role: str
    content: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)



class MessagePageResponse(BaseModel):
    session_id: int
    title: str
    page: int
    page_size: int
    total: int
    messages: list[MessageResponse]