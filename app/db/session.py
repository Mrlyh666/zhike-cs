"""Engine + SessionLocal;DB_URL 环境变量可覆盖默认 MySQL(测试用 sqlite)。"""
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings

# 模块级单例:sqlite:// 内存库下每次 create_engine 都是新库,必须共享
engine = create_engine(settings.db_url)


def get_engine() -> Engine:
    return engine


SessionLocal = sessionmaker(bind=engine)
