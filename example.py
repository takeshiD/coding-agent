"""使用例: Azure OpenAI コーディングエージェント

このサンプルコードでは、コーディングエージェントの基本的な使用方法を示します。
"""

import asyncio
import os
from pathlib import Path

from coding_agent import CodingAgent
from coding_agent.core.di_container import configure_model_provider, configure_search_provider, configure_storage_provider
from coding_agent.providers.model_provider import AzureOpenAIProvider, OpenAIProvider
from coding_agent.providers.search_provider import DuckDuckGoProvider
from coding_agent.providers.storage_provider import SQLiteStorageProvider


async def main() -> None:
    """メイン実行関数"""
    # 環境変数チェック
    # if not os.getenv("AZURE_OPENAI_API_KEY"):
    #     print("警告: AZURE_OPENAI_API_KEY が設定されていません")
    #     print("Azure OpenAI の API キーを環境変数に設定してください")
    #     return
    #
    # if not os.getenv("AZURE_OPENAI_ENDPOINT"):
    #     print("警告: AZURE_OPENAI_ENDPOINT が設定されていません")
    #     print("Azure OpenAI のエンドポイントを環境変数に設定してください")
    #     return

    # プロバイダー設定
    # configure_model_provider(
    #     AzureOpenAIProvider,
    #     model_id="gpt-4o",
    #     api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    #     endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    #     deployment=os.getenv("AZURE_DEPLOYMENT"),
    # )
    if not os.getenv("OPENAI_API_KEY"):
        print("警告: OPENAI_API_KEY が設定されていません")
        print("OpenAI の API キーを環境変数に設定してください")
        return

    configure_model_provider(
        OpenAIProvider,
        model_id="gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY"),
        # endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        # deployment=os.getenv("AZURE_DEPLOYMENT"),
    )

    configure_search_provider(DuckDuckGoProvider)

    configure_storage_provider(SQLiteStorageProvider, db_path="example.db")

    # エージェント作成
    agent = CodingAgent(working_directory=Path("./output"), session_id="example_session")

    print("🤖 OpenAI コーディングエージェント - 使用例")
    print("=" * 50)

    # 例1: 基本的なコード生成
    print("\n📝 例1: Python関数の生成")
    print("-" * 30)

    prompt1 = """
    Pythonで以下の仕様の関数を作成してください：
    - 関数名: calculate_fibonacci
    - 引数: n (整数)
    - 戻り値: フィボナッチ数列のn番目の値
    - 再帰ではなく、効率的な反復実装で
    - 適切なエラーハンドリングとドキュメント付き
    """

    result1 = await agent.generate_code(prompt1, context={"language": "python", "framework": None})
    print(result1)

    # 例2: React コンポーネント生成
    print("\n⚛️  例2: React コンポーネントの生成")
    print("-" * 30)

    prompt2 = """
    TypeScript + Reactで以下のコンポーネントを作成してください：
    - コンポーネント名: UserCard
    - Props: user (name, email, avatar), onEdit, onDelete
    - 機能: ユーザー情報の表示、編集・削除ボタン
    - スタイリング: Tailwind CSS使用
    - 型安全性を重視
    """

    result2 = await agent.generate_code(prompt2, context={"language": "typescript", "framework": "react"})
    print(result2)

    # 例3: インタラクティブな使用
    print("\n💬 例3: インタラクティブな会話")
    print("-" * 30)

    # 継続的な会話のシミュレーション
    conversation = [
        "Pythonでファイル操作を行うクラスを作成してください",
        "そのクラスにJSON形式でデータを保存する機能を追加してください",
        "エラーハンドリングを強化して、より安全にしてください",
    ]

    for i, msg in enumerate(conversation, 1):
        print(f"\nユーザー {i}: {msg}")
        print("エージェント:")
        response = await agent.generate_code(msg)
        print(response[:200] + "..." if len(response) > 200 else response)

    # 例4: Web検索との連携
    print("\n🔍 例4: Web検索機能の使用")
    print("-" * 30)

    search_result = agent.search_web("Python 最新のベストプラクティス 2024")
    print(f"検索結果: {search_result[:100]}...")

    # セッション保存
    agent.save_session()
    print("\n💾 セッションを保存しました")

    print("\n✅ 使用例が完了しました！")
    print("詳細な機能については CLI インターフェースをお試しください:")
    print("  coding-agent interactive")


if __name__ == "__main__":
    asyncio.run(main())
