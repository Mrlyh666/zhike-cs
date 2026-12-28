"""Engine + SessionLocal;DB_URL 环境变量可覆盖默认 MySQL(测试用 sqlite)。"""
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings

# 模块级单例:sqlite:// 内存库下每次 create_engine 都是新库,必须共享
_kwargs: dict = {}
if settings.db_url.startswith("sqlite"):
    # TestClient 在独立线程跑端点:内存库须共享单连接并允许跨线程
    from sqlalchemy.pool import StaticPool

    _kwargs = {"poolclass": StaticPool,
               "connect_args": {"check_same_thread": False}}
else:
    # 远程 MySQL 经代理访问:陈旧连接重连可能阻塞 30s+,取连接前先探活
    _kwargs = {"pool_pre_ping": True}
engine = create_engine(settings.db_url, **_kwargs)


def get_engine() -> Engine:
    return engine


SessionLocal = sessionmaker(bind=engine)
