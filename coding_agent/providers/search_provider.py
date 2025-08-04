"""検索プロバイダー

各種Web検索サービスへの統一インターフェースを提供します。
"""

import asyncio
import concurrent.futures
import os
from abc import ABC, abstractmethod
from typing import Any

from loguru import logger

try:
    from duckduckgo_search import DDGS
except ImportError:
    DDGS = None
    logger.warning("duckduckgo-search not installed. DuckDuckGo search will not work.")

try:
    from tavily import TavilyClient
except ImportError:
    TavilyClient = None
    logger.warning("tavily-python not installed. Tavily search will not work.")


class SearchResult:
    """検索結果を表すクラス"""

    def __init__(
        self,
        title: str,
        url: str,
        snippet: str,
        source: str = "unknown"
    ) -> None:
        """検索結果を初期化する."""
        self.title = title
        self.url = url
        self.snippet = snippet
        self.source = source

    def to_dict(self) -> dict[str, Any]:
        """検索結果を辞書形式に変換する."""
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "source": self.source
        }


class SearchProvider(ABC):
    """検索プロバイダーの基底クラス"""

    @abstractmethod
    async def search(
        self,
        query: str,
        max_results: int = 10,
        **kwargs: Any
    ) -> list[SearchResult]:
        """検索を実行"""
        pass


    def search_sync(
        self,
        query: str,
        max_results: int = 10,
        **kwargs: Any
    ) -> list[SearchResult]:
        """同期検索メソッド（非同期メソッドのラッパー）"""
        try:
            # 既存のイベントループがあるかチェック
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # すでにループが動いている場合は新しいタスクとして実行
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, self.search(query, max_results, **kwargs))
                    return future.result()
            else:
                # ループが動いていない場合は直接実行
                return asyncio.run(self.search(query, max_results, **kwargs))
        except RuntimeError:
            # フォールバック: 新しいループで実行
            return asyncio.run(self.search(query, max_results, **kwargs))

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """プロバイダー名を取得"""
        pass


class DuckDuckGoProvider(SearchProvider):
    """DuckDuckGo検索プロバイダー"""

    def __init__(self) -> None:
        """DuckDuckGo検索プロバイダーを初期化する."""
        if DDGS is None:
            raise ImportError("duckduckgo-search is required for DuckDuckGoProvider")
        self._client = DDGS()

    async def search(
        self,
        query: str,
        max_results: int = 10,
        **kwargs: Any
    ) -> list[SearchResult]:
        """DuckDuckGoで検索を実行"""
        try:
            results = []
            search_results = self._client.text(query, max_results=max_results)

            for result in search_results:
                search_result = SearchResult(
                    title=result.get("title", ""),
                    url=result.get("href", ""),
                    snippet=result.get("body", ""),
                    source="duckduckgo"
                )
                results.append(search_result)

            logger.info(f"DuckDuckGo search completed: {len(results)} results for '{query}'")
            return results

        except Exception as e:
            logger.error(f"DuckDuckGo search failed: {e}")
            return []

    @property
    def provider_name(self) -> str:
        """プロバイダー名を取得する."""
        return "duckduckgo"


class TavilyProvider(SearchProvider):
    """Tavily検索プロバイダー"""

    def __init__(self, api_key: str | None = None) -> None:
        """Tavily検索プロバイダーを初期化する."""
        if TavilyClient is None:
            raise ImportError("tavily-python is required for TavilyProvider")

        self.api_key = api_key or os.getenv("TAVILY_API_KEY")
        if not self.api_key:
            raise ValueError("Tavily API key is required")

        self._client = TavilyClient(api_key=self.api_key)

    async def search(
        self,
        query: str,
        max_results: int = 10,
        search_depth: str = "basic",
        **kwargs: Any
    ) -> list[SearchResult]:
        """Tavilyで検索を実行"""
        try:
            response = self._client.search(
                query=query,
                max_results=max_results,
                search_depth=search_depth,
                **kwargs
            )

            results = []
            for result in response.get("results", []):
                search_result = SearchResult(
                    title=result.get("title", ""),
                    url=result.get("url", ""),
                    snippet=result.get("content", ""),
                    source="tavily"
                )
                results.append(search_result)

            logger.info(f"Tavily search completed: {len(results)} results for '{query}'")
            return results

        except Exception as e:
            logger.error(f"Tavily search failed: {e}")
            return []

    @property
    def provider_name(self) -> str:
        """プロバイダー名を取得する."""
        return "tavily"


class BraveProvider(SearchProvider):
    """Brave検索プロバイダー（将来の拡張用）"""

    def __init__(self, api_key: str | None = None) -> None:
        """Brave検索プロバイダーを初期化する（未実装）."""
        self.api_key = api_key or os.getenv("BRAVE_API_KEY")
        if not self.api_key:
            logger.warning("Brave API key not found. Brave search will not work.")

    async def search(
        self,
        query: str,
        max_results: int = 10,
        **kwargs: Any
    ) -> list[SearchResult]:
        """Brave検索を実行（未実装）"""
        # TODO: Brave Search API の実装
        logger.warning("Brave search is not yet implemented")
        return []

    @property
    def provider_name(self) -> str:
        """プロバイダー名を取得する."""
        return "brave"


class MultiSearchProvider(SearchProvider):
    """複数の検索プロバイダーを組み合わせるプロバイダー"""

    def __init__(self, providers: list[SearchProvider]) -> None:
        """複数検索プロバイダーを初期化する."""
        self.providers = providers
        if not providers:
            raise ValueError("At least one search provider is required")

    async def search(
        self,
        query: str,
        max_results: int = 10,
        **kwargs: Any
    ) -> list[SearchResult]:
        """複数のプロバイダーで検索を実行"""
        all_results = []
        results_per_provider = max_results // len(self.providers)

        for provider in self.providers:
            try:
                results = await provider.search(
                    query,
                    max_results=results_per_provider,
                    **kwargs
                )
                all_results.extend(results)

            except Exception as e:
                logger.error(f"Search failed for provider {provider.provider_name}: {e}")

        # 重複除去とソート
        unique_results = self._deduplicate_results(all_results)
        return unique_results[:max_results]

    def _deduplicate_results(self, results: list[SearchResult]) -> list[SearchResult]:
        """URLベースで重複を除去"""
        seen_urls = set()
        unique_results = []

        for result in results:
            if result.url not in seen_urls:
                seen_urls.add(result.url)
                unique_results.append(result)

        return unique_results

    @property
    def provider_name(self) -> str:
        """プロバイダー名を取得する."""
        provider_names = [p.provider_name for p in self.providers]
        return f"multi({','.join(provider_names)})"
