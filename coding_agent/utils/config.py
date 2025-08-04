"""設定管理ユーティリティ

アプリケーション設定の読み書きを提供します。
"""

import json
import os
from pathlib import Path
from typing import Any

import yaml
from loguru import logger


def get_config_path() -> Path:
    """設定ファイルのパスを取得"""
    # 環境変数で指定された場合はそれを使用
    if config_path := os.getenv("CODING_AGENT_CONFIG"):
        return Path(config_path)

    # デフォルトの設定ファイルパス
    config_dir = Path.home() / ".coding-agent"
    config_dir.mkdir(exist_ok=True)
    return config_dir / "config.yaml"


def get_default_config() -> dict[str, Any]:
    """デフォルト設定を取得"""
    return {
        "model": {
            "provider": "azure",
            "azure": {
                "model_id": "gpt-4o",
                "api_version": "2024-10-21"
            },
            "openai": {
                "model_id": "gpt-4"
            }
        },
        "search": {
            "provider": "duckduckgo",
            "tavily": {
                "search_depth": "basic",
                "max_results": 10
            }
        },
        "storage": {
            "provider": "sqlite",
            "sqlite": {
                "db_path": "coding_agent.db"
            },
            "json": {
                "storage_dir": "storage"
            }
        },
        "agent": {
            "working_directory": ".",
            "debug_mode": False,
            "session_timeout": 3600,
            "max_history": 100
        },
        "cli": {
            "show_banner": True,
            "auto_save": True,
            "color_output": True
        }
    }


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """設定ファイルを読み込み"""
    if config_path is None:
        config_path = get_config_path()

    # デフォルト設定を取得
    config = get_default_config()

    if not config_path.exists():
        logger.info(f"設定ファイルが存在しません。デフォルト設定を使用: {config_path}")
        return config

    try:
        with open(config_path, encoding='utf-8') as f:
            if config_path.suffix.lower() == '.json':
                user_config = json.load(f)
            else:  # YAML
                user_config = yaml.safe_load(f)

        # 設定をマージ
        config = merge_config(config, user_config or {})
        logger.info(f"設定ファイルを読み込みました: {config_path}")

    except Exception as e:
        logger.error(f"設定ファイル読み込みエラー: {e}")
        logger.info("デフォルト設定を使用します")

    return config


def save_config(config: dict[str, Any], config_path: Path | None = None) -> bool:
    """設定ファイルを保存"""
    if config_path is None:
        config_path = get_config_path()

    try:
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, 'w', encoding='utf-8') as f:
            if config_path.suffix.lower() == '.json':
                json.dump(config, f, ensure_ascii=False, indent=2)
            else:  # YAML
                yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

        logger.info(f"設定ファイルを保存しました: {config_path}")
        return True

    except Exception as e:
        logger.error(f"設定ファイル保存エラー: {e}")
        return False


def merge_config(default: dict[str, Any], user: dict[str, Any]) -> dict[str, Any]:
    """設定をマージ（ディープマージ）"""
    result = default.copy()

    for key, value in user.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = value

    return result


def get_env_config() -> dict[str, Any]:
    """環境変数から設定を取得"""
    env_config = {}

    # モデル設定
    if azure_key := os.getenv("AZURE_OPENAI_API_KEY"):
        env_config.setdefault("model", {}).setdefault("azure", {})["api_key"] = azure_key

    if azure_endpoint := os.getenv("AZURE_OPENAI_ENDPOINT"):
        env_config.setdefault("model", {}).setdefault("azure", {})["endpoint"] = azure_endpoint

    if azure_deployment := os.getenv("AZURE_DEPLOYMENT"):
        env_config.setdefault("model", {}).setdefault("azure", {})["deployment"] = azure_deployment

    if openai_key := os.getenv("OPENAI_API_KEY"):
        env_config.setdefault("model", {}).setdefault("openai", {})["api_key"] = openai_key

    # 検索設定
    if tavily_key := os.getenv("TAVILY_API_KEY"):
        env_config.setdefault("search", {}).setdefault("tavily", {})["api_key"] = tavily_key

    # ストレージ設定
    if db_path := os.getenv("CODING_AGENT_DB_PATH"):
        env_config.setdefault("storage", {}).setdefault("sqlite", {})["db_path"] = db_path

    if storage_dir := os.getenv("CODING_AGENT_STORAGE_DIR"):
        env_config.setdefault("storage", {}).setdefault("json", {})["storage_dir"] = storage_dir

    # プロバイダー選択
    if model_provider := os.getenv("CODING_AGENT_MODEL_PROVIDER"):
        env_config.setdefault("model", {})["provider"] = model_provider

    if search_provider := os.getenv("CODING_AGENT_SEARCH_PROVIDER"):
        env_config.setdefault("search", {})["provider"] = search_provider

    if storage_provider := os.getenv("CODING_AGENT_STORAGE_PROVIDER"):
        env_config.setdefault("storage", {})["provider"] = storage_provider

    # デバッグモード
    if os.getenv("CODING_AGENT_DEBUG", "").lower() == "true":
        env_config.setdefault("agent", {})["debug_mode"] = True

    return env_config


def get_merged_config() -> dict[str, Any]:
    """ファイル設定と環境変数設定をマージして取得"""
    file_config = load_config()
    env_config = get_env_config()

    return merge_config(file_config, env_config)
