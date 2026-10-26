"""测试全局环境:必须在任何 app.db 导入之前设置 DB_URL。

conftest.py 在所有调用顺序(pytest tests/test_db.py、全量、IDE 单文件)
下都先于测试模块导入,保证引擎单例不会在未设 DB_URL 时指向真实 MySQL。
"""
import os

os.environ.setdefault("DB_URL", "sqlite://")
