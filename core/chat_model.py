from langchain import chat_models

from rag_project.core.config import settings


def create_chat_model():
    base_url = settings.siliconflow_base_url.strip().rstrip("/").removesuffix("/chat/completions")
    return chat_models.init_chat_model(
        model=settings.siliconflow_model_name,
        model_provider="openai",
        base_url=base_url,
        api_key=settings.siliconflow_api_key.get_secret_value(),
        extra_body={"enable_thinking": settings.siliconflow_enable_thinking},
    )
