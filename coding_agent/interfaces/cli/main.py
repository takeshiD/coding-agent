"""メインCLIエントリーポイント

コーディングエージェントのコマンドラインインターフェースを実装します。
"""

import asyncio
import os
import sys
import uuid
from pathlib import Path

import typer
from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import Prompt
from rich.text import Text

from coding_agent import __version__
from coding_agent.core.agent import CodingAgent
from coding_agent.core.di_container import configure_model_provider, configure_search_provider, configure_storage_provider
from coding_agent.providers.model_provider import AzureOpenAIProvider, OpenAIProvider
from coding_agent.providers.search_provider import DuckDuckGoProvider, TavilyProvider
from coding_agent.providers.storage_provider import JSONStorageProvider, SQLiteStorageProvider

app = typer.Typer(name="coding-agent", help="Azure OpenAI対応のコーディングエージェント", add_completion=False)
console = Console()


class Config:
    """設定管理クラス"""

    def __init__(self) -> None:
        self.model_provider = "openai"  # azure, openai
        self.search_provider = "tavily"  # duckduckgo, tavily
        self.storage_provider = "sqlite"  # sqlite, json
        self.working_directory = Path.cwd()
        self.session_id: str | None = None
        self.debug = False

    @classmethod
    def from_env(cls) -> "Config":
        """環境変数から設定を読み込み"""
        config = cls()
        config.model_provider = os.getenv("CODING_AGENT_MODEL_PROVIDER", "azure")
        config.search_provider = os.getenv("CODING_AGENT_SEARCH_PROVIDER", "duckduckgo")
        config.storage_provider = os.getenv("CODING_AGENT_STORAGE_PROVIDER", "sqlite")
        config.debug = os.getenv("CODING_AGENT_DEBUG", "false").lower() == "true"
        return config


def setup_logging(debug: bool = False) -> None:
    """ログ設定"""
    logger.remove()
    level = "DEBUG" if debug else "INFO"
    logger.add(sys.stderr, level=level, format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level}</level> | {message}")


def setup_providers(config: Config) -> None:
    """プロバイダーを設定"""
    # モデルプロバイダー設定
    if config.model_provider == "azure":
        configure_model_provider(
            AzureOpenAIProvider,
            model_id=os.getenv("AZURE_MODEL_ID", "gpt-4o"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            deployment=os.getenv("AZURE_DEPLOYMENT"),
        )
    elif config.model_provider == "openai":
        configure_model_provider(OpenAIProvider, model_id=os.getenv("OPENAI_MODEL_ID", "gpt-4"), api_key=os.getenv("OPENAI_API_KEY"))
    else:
        raise ValueError(f"Unknown model provider: {config.model_provider}")

    # 検索プロバイダー設定
    if config.search_provider == "duckduckgo":
        configure_search_provider(DuckDuckGoProvider)
    elif config.search_provider == "tavily":
        configure_search_provider(TavilyProvider, api_key=os.getenv("TAVILY_API_KEY"))
    else:
        raise ValueError(f"Unknown search provider: {config.search_provider}")

    # ストレージプロバイダー設定
    if config.storage_provider == "sqlite":
        db_path = os.getenv("CODING_AGENT_DB_PATH", "coding_agent.db")
        configure_storage_provider(SQLiteStorageProvider, db_path=db_path)
    elif config.storage_provider == "json":
        storage_dir = os.getenv("CODING_AGENT_STORAGE_DIR", "storage")
        configure_storage_provider(JSONStorageProvider, storage_dir=storage_dir)
    else:
        raise ValueError(f"Unknown storage provider: {config.storage_provider}")


def print_banner() -> None:
    """バナーを表示"""
    banner = Text()
    banner.append("🤖 ", style="blue")
    banner.append("Coding Agent", style="bold blue")
    banner.append(" - Azure OpenAI対応コーディングエージェント", style="dim")

    console.print(Panel(banner, border_style="blue"))


@app.command()
def interactive(
    model_provider: str = typer.Option("azure", help="モデルプロバイダー (azure/openai)"),
    search_provider: str = typer.Option("duckduckgo", help="検索プロバイダー (duckduckgo/tavily)"),
    storage_provider: str = typer.Option("sqlite", help="ストレージプロバイダー (sqlite/json)"),
    working_dir: str = typer.Option(".", help="作業ディレクトリ"),
    session_id: str | None = typer.Option(None, help="セッションID"),
    debug: bool = typer.Option(False, help="デバッグモード"),
) -> None:
    """インタラクティブモードで実行"""
    setup_logging(debug)
    print_banner()

    # 設定
    config = Config()
    config.model_provider = model_provider
    config.search_provider = search_provider
    config.storage_provider = storage_provider
    config.working_directory = Path(working_dir).resolve()
    config.session_id = session_id or str(uuid.uuid4())[:8]
    config.debug = debug

    # プロバイダー設定
    try:
        setup_providers(config)
    except Exception as e:
        console.print(f"[red]プロバイダー設定エラー: {e}[/red]")
        raise typer.Exit(1)

    # エージェント作成
    try:
        agent = CodingAgent(working_directory=config.working_directory, session_id=config.session_id)

        console.print("[green]✓[/green] エージェント初期化完了")
        console.print(f"[dim]セッション: {config.session_id}[/dim]")
        console.print(f"[dim]作業ディレクトリ: {config.working_directory}[/dim]")
        console.print()

    except Exception as e:
        console.print(f"[red]エージェント初期化エラー: {e}[/red]")
        raise typer.Exit(1)

    # インタラクティブループ
    console.print("[yellow]コーディングエージェントへようこそ！[/yellow]")
    console.print("[dim]コマンド: /help, /exit, /history, /clear[/dim]")
    console.print()

    while True:
        try:
            user_input = Prompt.ask("[bold blue]You[/bold blue]")

            if not user_input.strip():
                continue

            # コマンド処理
            if user_input.startswith("/"):
                command = user_input[1:].lower().strip()

                if command == "exit":
                    break
                if command == "help":
                    show_help()
                elif command == "history":
                    show_history(agent)
                elif command == "clear":
                    agent.clear_session()
                    console.print("[green]セッションをクリアしました[/green]")
                elif command.startswith("save"):
                    agent.save_session()
                    console.print("[green]セッションを保存しました[/green]")
                else:
                    console.print(f"[red]不明なコマンド: {command}[/red]")
                continue

            # エージェントに送信
            console.print("\n[bold green]Agent[/bold green]:")
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
                transient=True,
            ) as progress:
                task = progress.add_task("考え中...", total=None)

                try:
                    agent.print_response(user_input, stream=True)
                except Exception as e:
                    console.print(f"[red]エラー: {e}[/red]")

            console.print()

        except KeyboardInterrupt:
            console.print("\n[yellow]終了しています...[/yellow]")
            break
        except EOFError:
            break

    console.print("[green]さようなら！[/green]")


@app.command()
def generate(
    prompt: str = typer.Argument(..., help="生成プロンプト"),
    language: str | None = typer.Option(None, help="プログラミング言語"),
    framework: str | None = typer.Option(None, help="フレームワーク"),
    output_file: str | None = typer.Option(None, help="出力ファイル"),
    model_provider: str = typer.Option("azure", help="モデルプロバイダー"),
    working_dir: str = typer.Option(".", help="作業ディレクトリ"),
    debug: bool = typer.Option(False, help="デバッグモード"),
) -> None:
    """バッチモードでコード生成"""
    setup_logging(debug)

    config = Config()
    config.model_provider = model_provider
    config.debug = debug
    config.session_id = str(uuid.uuid4())[:8]

    try:
        setup_providers(config)
        agent = CodingAgent(session_id=config.session_id)

        # コンテキスト作成
        context = {}
        if language:
            context["language"] = language
        if framework:
            context["framework"] = framework

        # コード生成
        console.print(f"[blue]プロンプト:[/blue] {prompt}")
        if context:
            console.print(f"[dim]コンテキスト: {context}[/dim]")
        console.print()

        # generate_codeはstr | AsyncGenerator[str, None]を返すため、streamは使わない
        response_result = asyncio.run(agent.generate_code(prompt, context, stream=False))

        # streamがFalseの場合は必ずstrが返される
        response = str(response_result)

        if output_file:
            Path(output_file).write_text(response, encoding="utf-8")
            console.print(f"[green]✓[/green] {output_file} に保存しました")
        else:
            console.print(response)

    except Exception as e:
        console.print(f"[red]エラー: {e}[/red]")
        raise typer.Exit(1)


def show_help() -> None:
    """ヘルプを表示"""
    help_text = """
[bold blue]利用可能なコマンド:[/bold blue]

[yellow]/help[/yellow]     - このヘルプを表示
[yellow]/exit[/yellow]     - エージェントを終了
[yellow]/history[/yellow]  - 会話履歴を表示
[yellow]/clear[/yellow]    - セッションをクリア
[yellow]/save[/yellow]     - セッションを保存

[bold blue]使い方:[/bold blue]
- 通常のメッセージはエージェントに送信されます
- Ctrl+C または /exit で終了できます
- セッション情報は自動的に保存されます
"""
    console.print(Panel(help_text.strip(), title="ヘルプ", border_style="yellow"))


def show_history(agent: CodingAgent) -> None:
    """履歴を表示"""
    try:
        history = agent.get_session_history()
        if not history:
            console.print("[dim]履歴がありません[/dim]")
            return

        console.print(f"[blue]セッション履歴 ({len(history)} 件):[/blue]")
        for entry in history[-10:]:  # 直近10件
            role = entry.get("role", "unknown")
            content = entry.get("content", "")[:100]
            timestamp = entry.get("timestamp", "")

            if role == "user":
                console.print(f"[bold blue]You[/bold blue] ({timestamp}): {content}")
            elif role == "assistant":
                console.print(f"[bold green]Agent[/bold green] ({timestamp}): {content}")
    except Exception as e:
        console.print(f"[red]履歴読み込みエラー: {e}[/red]")


@app.command()
def version() -> None:
    """バージョン情報を表示"""
    console.print(f"Coding Agent v{__version__}")


def main() -> None:
    """メインエントリーポイント"""
    app()
