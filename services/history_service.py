from rag_project.repositories.chat_repository import ChatRepository
from langchain_core.messages import HumanMessage,AIMessage


class HistoryService:
    def __init__(self, repository: ChatRepository):
        self.repository = repository

    def create_session(self,title:str):
        title = title.strip()

        if not title:
            raise ValueError("会话标题不能为空")

        try:
            chat = self.repository.create_chat_session(title)
            session_id = chat.id
            self.repository.session.commit()
            return{"session_id":session_id,"title":title}
        except Exception as e:
            self.repository.session.rollback()
            raise e

    def save_round(self,session_id:int,question:str,answer:str):
        chat = self.repository.get_session(session_id)
        if not chat:
            raise LookupError("会话不存在")

        try:
            self.repository.add_message(session_id,content = question,role = "user")
            self.repository.add_message(session_id,content = answer,role = "assistant")
            self.repository.session.commit()
        except Exception as e:
            self.repository.session.rollback()
            raise e





    def get_all_sessions(self):
        return self.repository.get_all_sessions()


    def get_session(self,session_id:int):
        if not session_id:
            raise ValueError("会话ID不能为空")
        if session_id <= 0:
            raise ValueError("会话ID必须大于0")
        return self.repository.get_session(session_id)


    def get_messages(self,session_id:int,order :str,page:int,page_size:int):
        chat = self.repository.get_session(session_id)
        if not chat:
            raise LookupError("会话不存在")
        return self.repository.get_messages(session_id,order,page,page_size)

    def get_chat_history(self,session_id:int):
        if not session_id:
            raise ValueError("会话ID不能为空")
        if not self.repository.get_session(session_id):
            raise LookupError("会话不存在")

        messages = self.repository.get_recent_messages(session_id,limit=10)

        history = []
        for message in messages:
            if message.role == "user":
                history.append(HumanMessage(content=message.content))
            elif message.role == "assistant":
                history.append(AIMessage(content=message.content))

        return history
