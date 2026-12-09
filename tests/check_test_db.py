from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from rag_project.core.config import settings


prod_url = make_url(
    settings.mysql_database_url.get_secret_value()
)

test_url = make_url(
    settings.mysql_test_database_url.get_secret_value()
)

print("正式数据库：")
print("Host:", prod_url.host)
print("Port:", prod_url.port)
print("Database:", prod_url.database)

print("\n测试数据库配置：")
print("Host:", test_url.host)
print("Port:", test_url.port)
print("Database:", test_url.database)


engine = create_engine(
    settings.mysql_test_database_url.get_secret_value()
)

try:
    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT DATABASE(), @@hostname, @@port")
        ).one()

        print("\n实际连接结果：")
        print("Database:", result[0])
        print("Host:", result[1])
        print("Port:", result[2])

finally:
    engine.dispose()