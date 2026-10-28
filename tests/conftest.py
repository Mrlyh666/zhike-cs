"""测试全局环境:必须在任何 app.db 导入之前设置 DB_URL。

conftest.py 在所有调用顺序(pytest tests/test_db.py、全量、IDE 单文件)
下都先于测试模块导入,保证引擎单例不会在未设 DB_URL 时指向真实 MySQL。
"""
import os

os.environ.setdefault("DB_URL", "sqlite://")
# Ch03:单测不触真实外部服务——嵌入 key 强制空(语义路径走降级),Milvus 指向不可达本地地址;
# setdefault 与 DB_URL 同模式,个别测试需要时仍可显式覆盖
os.environ.setdefault("SILICONFLOW_API_KEY", "")
os.environ.setdefault("MILVUS_URI", "http://127.0.0.1:1")
