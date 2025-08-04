"""Azure OpenAI対応コーディングエージェント

agnoフレームワークを利用してAzure OpenAIで動作する
コーディングエージェントを提供します。
"""

from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from agno.agent import Agent
from agno.tools.file import FileTools
from loguru import logger

from coding_agent.core.di_container import get_container
from coding_agent.providers.model_provider import ModelProvider
from coding_agent.providers.search_provider import SearchProvider
from coding_agent.providers.storage_provider import StorageProvider


class CodingAgent:
    """Azure OpenAI対応コーディングエージェント"""

    def __init__(
        self,
        model_provider: ModelProvider | None = None,
        search_provider: SearchProvider | None = None,
        storage_provider: StorageProvider | None = None,
        working_directory: Path | None = None,
        session_id: str | None = None
    ) -> None:
        """コーディングエージェントを初期化します.

        Args:
            model_provider: AIモデルプロバイダー。Noneの場合はDIコンテナから取得
            search_provider: 検索プロバイダー。Noneの場合はDIコンテナから取得
            storage_provider: ストレージプロバイダー。Noneの場合はDIコンテナから取得
            working_directory: 作業ディレクトリ。Noneの場合は現在のディレクトリ
            session_id: セッションID。Noneの場合は"default"

        """
        self.container = get_container()

        # DIコンテナから依存関係を取得
        self._model_provider = model_provider or self.container.get(ModelProvider)
        self._search_provider = search_provider or self.container.get(SearchProvider)
        self._storage_provider = storage_provider or self.container.get(StorageProvider)

        self.working_directory = working_directory or Path.cwd()
        self.session_id = session_id or "default"

        # Agno Agentインスタンス
        self._agent: Agent | None = None
        self._initialize_agent()

    def _initialize_agent(self) -> None:
        """Agno Agentを初期化"""
        try:
            # モデルプロバイダーからAgentを取得
            self._agent = self._model_provider.get_agent(
                name="CodingAgent",
                description="Python, TypeScript, Reactのコード生成に特化したAIエージェント",
                instructions=[
                    "あなたはPython、TypeScript、Reactのコード生成に特化したエージェントです。",
                    "ユーザーの要求に基づいて高品質なコードを生成してください。",
                    "セキュリティ、パフォーマンス、保守性を重視してください。",
                    "適切なドキュメントとコメントを含めてください。"
                ],
                tools=[
                    FileTools(
                        base_dir=self.working_directory,
                        save_files=True,
                        read_files=True,
                        list_files=True
                    )
                ],
                storage=self._storage_provider.get_storage(
                    session_id=self.session_id,
                    table_name="coding_agent_sessions"
                ),
                markdown=True,
                show_tool_calls=True,
                add_history_to_messages=True,
                debug_mode=False
            )

            logger.info(f"CodingAgentを初期化しました - Session: {self.session_id}")

        except Exception as e:
            logger.error(f"Agent初期化に失敗: {e}")
            raise

    async def generate_code(
        self,
        prompt: str,
        context: dict[str, Any] | None = None,
        stream: bool = False
    ) -> str | AsyncGenerator[str, None]:
        """コード生成"""
        if not self._agent:
            raise RuntimeError("Agent が初期化されていません")

        # この時点でself._agentは確実に非Noneなので、型チェッカーのために明示的にアサート
        agent = self._agent

        try:
            # プロンプトを強化
            enhanced_prompt = self._enhance_prompt(prompt, context)

            if stream:
                # ストリーミングの場合はAsyncGeneratorを返す
                async def stream_generator() -> AsyncGenerator[str, None]:
                    # agnoのAgentにrun_streamがない場合は、通常のrunを使用してシミュレート
                    if hasattr(agent, 'run_stream'):
                        # run_streamがある場合は使用（ただし型エラーを避けるためtry-except）
                        try:
                            async for chunk in agent.run_stream(enhanced_prompt):  # type: ignore
                                yield chunk
                        except AttributeError:
                            # run_streamが実際には存在しない場合
                            run_response = agent.run(enhanced_prompt)
                            content = run_response.content if run_response and hasattr(run_response, 'content') else str(run_response)
                            if content:
                                yield content
                    else:
                        # ストリーミングがサポートされていない場合は、一度に結果を返す
                        run_response = agent.run(enhanced_prompt)
                        content = run_response.content if run_response and hasattr(run_response, 'content') else str(run_response)
                        if content:
                            yield content
                return stream_generator()
            else:
                run_response = agent.run(enhanced_prompt)
                if run_response and hasattr(run_response, 'content'):
                    return run_response.content
                else:
                    return str(run_response) if run_response else ""

        except Exception as e:
            logger.error(f"コード生成エラー: {e}")
            raise

    def _enhance_prompt(self, prompt: str, context: dict[str, Any] | None = None) -> str:
        """コンテキストを考慮してプロンプトを強化"""
        enhanced = f"作業ディレクトリ: {self.working_directory}\n\n"

        if context:
            if "language" in context:
                enhanced += f"言語: {context['language']}\n"
            if "framework" in context:
                enhanced += f"フレームワーク: {context['framework']}\n"
            if "requirements" in context:
                enhanced += f"要件: {context['requirements']}\n"
            enhanced += "\n"

        enhanced += prompt
        return enhanced

    def print_response(self, prompt: str, **kwargs: Any) -> None:
        """レスポンスを画面に出力"""
        if not self._agent:
            raise RuntimeError("Agent が初期化されていません")

        self._agent.print_response(prompt, **kwargs)

    def search_web(self, query: str) -> str:
        """Web検索機能"""
        results = self._search_provider.search_sync(query)

        if not results:
            return "検索結果が見つかりませんでした。"

        # 検索結果を文字列形式に変換
        formatted_results = []
        for i, result in enumerate(results[:5], 1):  # 上位5件
            formatted_results.append(
                f"{i}. {result.title}\n"
                f"   URL: {result.url}\n"
                f"   内容: {result.snippet}\n"
            )

        return "\n".join(formatted_results)

    def save_session(self) -> None:
        """セッション情報を保存"""
        logger.info(f"セッションを保存: {self.session_id}")

    def load_session(self, session_id: str) -> None:
        """セッション情報を読み込み"""
        self.session_id = session_id
        self._initialize_agent()
        logger.info(f"セッションを読み込み: {session_id}")

    def get_session_history(self) -> list[dict[str, Any]]:
        """セッション履歴を取得"""
        if not self._agent or not self._agent.storage:
            return []

        # ストレージから履歴を取得
        try:
            # agnoのストレージシステムから履歴を取得 (適切なメソッドを使用)
            if hasattr(self._agent.storage, 'get_runs'):
                runs = self._agent.storage.get_runs(session_id=self.session_id)
            else:
                # 代替方法
                return []
            
            history = []

            for run in runs:
                # メッセージを履歴形式に変換
                if hasattr(run, 'messages'):
                    for message in run.messages:
                        history.append({
                            "role": getattr(message, 'role', 'unknown'),
                            "content": getattr(message, 'content', ''),
                            "timestamp": run.created_at.isoformat() if hasattr(run, 'created_at') and run.created_at else ""
                        })

            return history

        except Exception as e:
            logger.warning(f"履歴取得エラー: {e}")
            return []

    def clear_session(self) -> None:
        """セッションをクリア"""
        if self._agent and self._agent.storage:
            try:
                # セッションのデータを削除
                self._agent.storage.delete_session(self.session_id)
                # エージェントを再初期化
                self._initialize_agent()
            except Exception as e:
                logger.warning(f"セッションクリアエラー: {e}")

        logger.info(f"セッションをクリア: {self.session_id}")
