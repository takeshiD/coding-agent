"""モデルプロバイダー

各種AIモデルへの統一インターフェースを提供します。
"""

import os
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Iterator
from typing import Any

from agno.agent import Agent, RunResponse
from agno.models.azure.openai_chat import AzureOpenAI
from agno.models.openai import OpenAIChat
from loguru import logger


class ModelProvider(ABC):
    """AIモデルプロバイダーの基底クラス"""

    @abstractmethod
    async def generate_response(
        self, prompt: str, context: dict[str, Any] | None = None, stream: bool = False
    ) -> str | AsyncGenerator[str, None]:
        """レスポンスを生成"""
        pass

    @abstractmethod
    def get_agent(self, **kwargs: Any) -> Agent:
        """Agno Agentインスタンスを取得"""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """モデル名を取得"""
        pass


class AzureOpenAIProvider(ModelProvider):
    """Azure OpenAIプロバイダー"""

    def __init__(
        self,
        model_id: str = "gpt-4o",
        api_key: str | None = None,
        endpoint: str | None = None,
        deployment: str | None = None,
        api_version: str = "2024-02-15-preview",
    ) -> None:
        """Azure OpenAIプロバイダーを初期化する."""
        self.model_id = model_id
        self.api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY")
        self.endpoint = endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        self.deployment = deployment or os.getenv("AZURE_DEPLOYMENT")
        self.api_version = api_version

        if not self.api_key:
            logger.warning("Azure OpenAI API key not found. Some features may not work.")

    def get_agent(self, **kwargs: Any) -> Agent:
        """Agno Agentインスタンスを取得"""
        # Azure OpenAIモデルを作成
        model = AzureOpenAI(
            id=self.model_id,
            api_key=self.api_key,
            azure_endpoint=self.endpoint,
            azure_deployment=self.deployment,
            api_version=self.api_version,
        )

        # エージェントを作成
        agent = Agent(model=model, **kwargs)
        logger.info(f"Created Azure OpenAI agent with model: {self.model_id}")

        return agent

    async def generate_response(
        self, prompt: str, context: dict[str, Any] | None = None, stream: bool = False
    ) -> str | AsyncGenerator[str, None]:
        """レスポンスを生成"""
        agent = self.get_agent()

        # コンテキストがある場合は追加
        full_prompt = f"Context: {context}\n\nPrompt: {prompt}" if context else prompt

        if stream:
            # ストリーミングレスポンス
            async def stream_generator() -> AsyncGenerator[str, None]:
                # agnoのrunメソッドでstreamパラメータを試す
                try:
                    response = agent.run(full_prompt, stream=True)
                    if isinstance(response, Iterator):
                        for chunk in response:
                            if isinstance(chunk, RunResponse):
                                yield str(chunk.content)
                            elif chunk:
                                yield str(chunk)
                    else:
                        # if stream is not supported
                        if response.content is not None:
                            content = response.content if response and hasattr(response, "content") else str(response)
                            if content:
                                yield content
                except (TypeError, AttributeError):
                    # if stream is not supported
                    response = agent.run(full_prompt)
                    content = response.content if response and hasattr(response, "content") else str(response)
                    if content:
                        yield content

            return stream_generator()
        # 通常のレスポンス
        response: RunResponse = agent.run(full_prompt)
        if response.content is not None:
            return response.content
        return str(response) if response else ""

    @property
    def model_name(self) -> str:
        """Azure OpenAIモデル名を取得します.

        Returns:
            Azure OpenAIモデルの識別名

        """
        return f"azure-openai-{self.model_id}"


class OpenAIProvider(ModelProvider):
    """OpenAIプロバイダー（標準OpenAI API用）"""

    def __init__(self, model_id: str = "gpt-4o", api_key: str | None = None) -> None:
        """OpenAIプロバイダーを初期化します.

        Args:
            model_id: 使用するOpenAIモデルのID
            api_key: OpenAI APIキー。Noneの場合は環境変数から取得

        """
        self.model_id = model_id
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")

        if not self.api_key:
            logger.warning("OpenAI API key not found. Some features may not work.")

    def get_agent(self, **kwargs: Any) -> Agent:
        """Agno Agentインスタンスを取得"""
        # OpenAIモデルを作成
        model = OpenAIChat(id=self.model_id, api_key=self.api_key)

        # エージェントを作成
        agent = Agent(model=model, **kwargs)
        logger.info(f"Created OpenAI agent with model: {self.model_id}")

        return agent

    async def generate_response(
        self, prompt: str, context: dict[str, Any] | None = None, stream: bool = False
    ) -> str | AsyncGenerator[str, None]:
        """レスポンスを生成"""
        agent = self.get_agent()

        # コンテキストがある場合は追加
        full_prompt = f"Context: {context}\n\nPrompt: {prompt}" if context else prompt

        if stream:
            # ストリーミングレスポンス
            async def stream_generator() -> AsyncGenerator[str, None]:
                # agnoのrunメソッドでstreamパラメータを試す
                try:
                    response = agent.run(full_prompt, stream=True)
                    if isinstance(response, Iterator):
                        for chunk in response:
                            if isinstance(chunk, RunResponse):
                                yield str(chunk.content)
                            elif chunk:
                                yield str(chunk)
                    else:
                        # if stream is not supported
                        if response.content is not None:
                            content = response.content if response and hasattr(response, "content") else str(response)
                            if content:
                                yield content
                except (TypeError, AttributeError):
                    # if stream is not supported
                    response = agent.run(full_prompt)
                    content = response.content if response and hasattr(response, "content") else str(response)
                    if content:
                        yield content

            return stream_generator()
        # 通常のレスポンス
        response: RunResponse = agent.run(full_prompt)
        if response.content is not None:
            return response.content
        return str(response) if response else ""

    @property
    def model_name(self) -> str:
        """OpenAIモデル名を取得します.

        Returns:
            OpenAIモデルの識別名

        """
        return f"openai-{self.model_id}"


class ReasoningModelProvider(ModelProvider):
    """推論モデル対応プロバイダー（o3, GPT-4.1等）"""

    def __init__(
        self,
        base_model_id: str = "gpt-4o-mini",
        reasoning_model_id: str = "gpt-4.1",
        api_key: str | None = None,
        endpoint: str | None = None,
        deployment: str | None = None,
        api_version: str = "2024-10-21",
    ) -> None:
        """推論モデル対応プロバイダーを初期化します.

        Args:
            base_model_id: ベースモデルのID
            reasoning_model_id: 推論モデルのID (o3, GPT-4.1等)
            api_key: Azure OpenAI APIキー。Noneの場合は環境変数から取得
            endpoint: Azure OpenAIエンドポイント。Noneの場合は環境変数から取得
            deployment: Azure OpenAIデプロイメント。Noneの場合は環境変数から取得
            api_version: Azure OpenAI APIバージョン

        """
        self.base_model_id = base_model_id
        self.reasoning_model_id = reasoning_model_id
        self.api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY")
        self.endpoint = endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        self.deployment = deployment or os.getenv("AZURE_DEPLOYMENT")
        self.api_version = api_version

        if not self.api_key:
            logger.warning("Azure OpenAI API key not found. Some features may not work.")

    def get_agent(self, **kwargs: Any) -> Agent:
        """推論モデル対応Agentインスタンスを取得"""
        # ベースモデル
        base_model = AzureOpenAI(
            id=self.base_model_id,
            api_key=self.api_key,
            azure_endpoint=self.endpoint,
            azure_deployment=self.deployment,
            api_version=self.api_version,
        )

        # 推論モデル
        reasoning_model = AzureOpenAI(
            id=self.reasoning_model_id,
            api_key=self.api_key,
            azure_endpoint=self.endpoint,
            azure_deployment=self.deployment,
            api_version=self.api_version,
        )

        # 推論モデル対応エージェントを作成
        agent = Agent(model=base_model, reasoning_model=reasoning_model, **kwargs)

        logger.info(f"Created reasoning agent: {self.base_model_id} + {self.reasoning_model_id}")
        return agent

    async def generate_response(
        self, prompt: str, context: dict[str, Any] | None = None, stream: bool = False
    ) -> str | AsyncGenerator[str, None]:
        """レスポンスを生成"""
        agent = self.get_agent()

        # コンテキストがある場合は追加
        full_prompt = f"Context: {context}\n\nPrompt: {prompt}" if context else prompt

        if stream:
            # ストリーミングレスポンス
            async def stream_generator() -> AsyncGenerator[str, None]:
                # agnoのrunメソッドでstreamパラメータを試す
                try:
                    response = agent.run(full_prompt, stream=True)
                    if isinstance(response, Iterator):
                        for chunk in response:
                            if isinstance(chunk, RunResponse):
                                yield str(chunk.content)
                            elif chunk:
                                yield str(chunk)
                    else:
                        # if stream is not supported
                        if response.content is not None:
                            content = response.content if response and hasattr(response, "content") else str(response)
                            if content:
                                yield content
                except (TypeError, AttributeError):
                    # if stream is not supported
                    response = agent.run(full_prompt)
                    content = response.content if response and hasattr(response, "content") else str(response)
                    if content:
                        yield content

            return stream_generator()
        # 通常のレスポンス
        response: RunResponse = agent.run(full_prompt)
        if response.content is not None:
            return response.content
        return str(response) if response else ""

    @property
    def model_name(self) -> str:
        """推論モデル名を取得します.

        Returns:
            推論モデルの識別名（ベースモデル + 推論モデル）

        """
        return f"reasoning-{self.base_model_id}-{self.reasoning_model_id}"
