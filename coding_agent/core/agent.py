"""Azure OpenAI対応コーディングエージェント

agnoフレームワークを利用してAzure OpenAIで動作する
コーディングエージェントを提供します。
"""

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
    ):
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
                        base_dir=str(self.working_directory),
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
    ) -> str:
        """コード生成"""
        if not self._agent:
            raise RuntimeError("Agent が初期化されていません")

        try:
            # プロンプトを強化
            enhanced_prompt = self._enhance_prompt(prompt, context)

            if stream:
                response = ""
                async for chunk in self._agent.run_stream(enhanced_prompt):
                    response += chunk
                    yield chunk
                return response
            else:
                run_response = self._agent.run(enhanced_prompt)
                return run_response.content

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

    def print_response(self, prompt: str, **kwargs) -> None:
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
            # agnoのストレージシステムから履歴を取得
            runs = self._agent.storage.get_all_runs(self.session_id)
            history = []

            for run in runs:
                # メッセージを履歴形式に変換
                for message in run.messages:
                    history.append({
                        "role": message.role,
                        "content": message.content,
                        "timestamp": run.created_at.isoformat() if run.created_at else ""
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
