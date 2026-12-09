from sqlalchemy import select,func
from rag_project.models import ChatMessage, ChatSession
from rag_project.database.database import get_session
class ChatRepository():
    def __init__(self, session):
            self.session = session

    #创建会话
    def create_chat_session(self,title:str):
        chat = ChatSession(
            title = title
        )
        self.session.add(chat)
        self.session.flush()
        return chat


    # 创建消息
    def add_message(
            self,session_id:int,
            content:str,
            role:str
    ):
        message = ChatMessage(
            session_id = session_id,
            role = role,
            content = content,
        )
        self.session.add(message)
        self.session.flush()
        # return {
        #     "id": message.id,
        #     "session_id": session_id,
        #     "role": role,
        #     "content": content,
        #     "created_at": message.created_at,
        # }
        return message


    #获取会话列表
    def get_all_sessions(self):
        stmt = select(ChatSession).order_by(ChatSession.id.desc())
        chats = self.session.scalars(stmt).all()
        results = []
        for chat in chats:
            result = {
                "id": chat.id,
                "title": chat.title,
                "created_at": chat.created_at,
            }
            results.append(result)
        return results



    #根据id获取会话
    def get_session(self,session_id:int):
        chat = self.session.get(ChatSession, session_id)
        if chat is None:
            return None
        return {
            "id": chat.id,
            "title": chat.title,
            "created_at": chat.created_at,
        }




    # 分页查询会话消息
    def get_messages(self,session_id,order = "asc",page = 1,page_size = 10):
        #  if page < 1 or not 1 <= page_size <= 100:
        #     raise ValueError("分页参数不合法")
        # if order not in ("asc", "desc"):
        #     raise ValueError("排序方式不合法")
        #
        chat = self.session.get(ChatSession, session_id)
        #
        # if not chat:
        #     raise ValueError("会话不存在")

        #计算总消息数
        count_stmt = (
            select(func.count())
            .select_from(ChatMessage)
            .where(ChatMessage.session_id == session_id)
        )

        total = self.session.scalar(count_stmt)
        offset = (page - 1) * page_size
        if order == "asc":
            stmt = (select(ChatMessage)
                    .where(ChatMessage.session_id ==session_id)
                    .order_by(ChatMessage.created_at.asc(),
                              ChatMessage.id.asc())
                    .offset(offset)
                    .limit(page_size))
        else:
            stmt = (select(ChatMessage)
                    .where(ChatMessage.session_id ==session_id)
                    .order_by(ChatMessage.created_at.desc(),
                              ChatMessage.id.desc())
                    .offset(offset)
                    .limit(page_size))

        messages = self.session.scalars(stmt).all()
        return {
            "session_id": session_id,
            "title": chat.title,
            "page": page,
            "page_size": page_size,
            "total": total,
            "messages": messages
        }

    # 查询某个会话所有消息
    def query_message_by_session(self,session_id):
        chat = self.session.get(ChatSession, session_id)
        if chat:
            messages = chat.messages
            return {
                "session_id": session_id,
                "title": chat.title,
                "messages": messages
            }




    #查询某个会话最近的消息
    def get_recent_messages(
            self,
            session_id:int,
            limit:int = 10
    ):
        stmt = (
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.id.desc())
            .limit(limit)
        )
        messages = self.session.scalars(stmt).all()
        return list(reversed(messages))


if __name__ == "__main__":
    session = next(get_session())
    chat_repository = ChatRepository(session)
    result = chat_repository.get_all_sessions()
    for session in result:
        print(session.title)
