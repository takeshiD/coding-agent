"""Azure OpenAI対応のコーディングエージェント

このパッケージは、agnoフレームワークを利用してAzure OpenAIで動作する
コーディングエージェントを提供します。
"""

__version__ = "0.1.0"

from .core.agent import CodingAgent
from .providers.model_provider import AzureOpenAIProvider, ModelProvider, OpenAIProvider
from .providers.search_provider import DuckDuckGoProvider, SearchProvider, TavilyProvider
from .providers.storage_provider import JSONStorageProvider, SQLiteStorageProvider, StorageProvider

__all__ = [
    "__version__",
    "CodingAgent",
    "ModelProvider", "AzureOpenAIProvider", "OpenAIProvider",
    "SearchProvider", "DuckDuckGoProvider", "TavilyProvider",
    "StorageProvider", "SQLiteStorageProvider", "JSONStorageProvider"
]
