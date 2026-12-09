from asyncio import to_thread
from collections.abc import AsyncIterator

from langchain_core.messages import BaseMessage

class ChatService:
    def __init__( self,rag_chain,rewrite_chain):
        self.rag_chain = rag_chain
        self.rewrite_chain = rewrite_chain

    def _prepare_input(self, question: str, chat_history: list[BaseMessage]) -> dict:

        #1. 改写问题
        if chat_history:
            search_question = self.rewrite_chain.invoke({"chat_history":chat_history,"question":question})
        else:
            search_question = question

        return {
            "search_question": search_question,
            "question": question,
            "chat_history": chat_history,
        }

    def ask(self, question: str, chat_history: list[BaseMessage]) -> str:
        return self.rag_chain.invoke(self._prepare_input(question, chat_history))

    async def astream(self, question: str, chat_history: list[BaseMessage]) -> AsyncIterator[str]:
        inputs = await to_thread(self._prepare_input, question, chat_history)
        async for chunk in self.rag_chain.astream(inputs):
            yield chunk