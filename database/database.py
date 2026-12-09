from sqlalchemy import create_engine
from rag_project.core.config import settings
from sqlalchemy.orm import Session
# DATABASE_URL = URL.create(
#     drivername="mysql+pymysql",  #使用mysql+pymysql驱动
#     password=settings.mysql_database_password.get_secret_value(),   #数据库密码
#     username="root",   #数据库用户名
#     host="localhost",   #数据库主机地址
#     port=3306,   #数据库端口号
#     database="rag_app",   #数据库名称
#     query = {"charset": "utf8mb4"}   #数据库字符集
# )
DATABASE_URL = settings.mysql_database_url.get_secret_value()

engine = create_engine(
    DATABASE_URL,  #数据库连接URL
    echo=True,  #开启SQL日志
    pool_pre_ping=True,  #开启连接池预检查
)



def get_session():
    with Session(engine) as session:
        yield session
