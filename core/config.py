from pydantic_settings import BaseSettings,SettingsConfigDict
from pydantic import SecretStr
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT.parent

class Settings(BaseSettings):

    # 硅基流动聊天模型配置
    siliconflow_api_key: SecretStr
    siliconflow_base_url: str
    siliconflow_model_name: str
    siliconflow_enable_thinking: bool = False

    #DeepSeek 配置
    deepseek_api_key: SecretStr
    deepseek_base_url: str
    deepseek_model_name: str
    #RAG 配置
    chroma_path: str = str(APP_DIR / "chroma_db")
    report_pdf_path: str | None = None
    top_k : int =5

    #数据库配置
    mysql_database_password: SecretStr
    mysql_database_url: SecretStr
    mysql_test_database_url: SecretStr

    #配置文件配置
    model_config = SettingsConfigDict(
        env_file=(ROOT / ".env", APP_DIR / ".env"),
        env_file_encoding="utf-8",
        hide_input_in_errors=True,
        extra="ignore"
    )
# print("ENV文件路径：", ROOT / ".env")
# print("ENV文件是否存在：", (ROOT / ".env").exists())
settings = Settings()
