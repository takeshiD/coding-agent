"""コアモジュール

このモジュールはコーディングエージェントのコア機能を提供します。
"""

from .agent import CodingAgent
from .di_container import DIContainer, inject, injectable

__all__ = [
    "CodingAgent",
    "DIContainer",
    "injectable",
    "inject",
]
