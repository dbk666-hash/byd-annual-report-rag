from pydantic import BaseModel, Field



class ChatRequest(BaseModel): # 请求模型
    session_id: int = Field(gt=0, description="会话ID")
    question : str = Field(description="请输入你的问题")


# 响应模型
class ChatResponse(BaseModel):
    answer: str = Field(description="模型回答")
    sources: list[str]
