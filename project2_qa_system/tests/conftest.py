"""pytest 共享夹具。

设计约束：
  1. 全部用例必须离线可跑 —— 不下载模型、不调外部 API。
  2. 生成器默认走 extractive 兜底（QA_BACKEND=extractive），避免每次跑测试都加载 3B。
     真实 3B 链路的验证放在 test_pipeline.py::test_local_generator_smoke，标 slow，默认跳过。
  3. 服务不真起 uvicorn，用 TestClient 直接调 ASGI app，端口冲突与进程残留都不存在。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# 必须在 import backend.* 之前设置：config.py 在导入期读取 QA_* 环境变量。
os.environ.setdefault("QA_BACKEND", "extractive")

PKG_ROOT = Path(__file__).resolve().parents[1]  # project2_qa_system/
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))


@pytest.fixture(scope="session")
def app():
    """导入即构建的 FastAPI 实例（模块级单例）。"""
    from backend.main import app as _app

    return _app


@pytest.fixture(scope="session")
def client(app):
    from fastapi.testclient import TestClient

    return TestClient(app)


@pytest.fixture(scope="session")
def corpus() -> list[dict]:
    from backend.retriever import load_corpus

    return load_corpus()
