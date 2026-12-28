from langchain import chat_models

from rag_project.core.config import settings


def create_chat_model():
    return chat_models.init_chat_model(
        model=settings.deepseek_model_name,
        model_provider="deepseek",
        base_url=settings.deepseek_base_url,
        api_key=settings.deepseek_api_key.get_secret_value(),
        # extra_body={"enable_thinking": settings.deepseek_enable_thinking},
    )
