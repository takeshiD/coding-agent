"""知識ベース管理クラス

各種ドキュメントからの知識抽出と検索機能を提供します。
"""

import hashlib
import json
from abc import ABC, abstractmethod
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel


class DocumentType(Enum):
    """ドキュメントタイプ"""

    PDF = "pdf"
    CODE = "code"
    TEXT = "text"
    MARKDOWN = "markdown"
    EXCEL = "excel"
    WORD = "word"


class KnowledgeEntry(BaseModel):
    """知識エントリのモデル"""

    id: str
    title: str
    content: str
    document_type: DocumentType
    source_path: str
    metadata: dict[str, Any] = {}
    embedding: list[float] | None = None
    created_at: datetime
    updated_at: datetime

    def to_dict(self) -> dict[str, Any]:
        """辞書形式に変換"""
        return {
            "id": self.id,
            "title": self.title,
            "content": self.content,
            "document_type": self.document_type.value,
            "source_path": self.source_path,
            "metadata": self.metadata,
            "embedding": self.embedding,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }


class DocumentProcessorInterface(ABC):
    """ドキュメント処理インターフェース"""

    @abstractmethod
    def process(self, file_path: Path) -> list[KnowledgeEntry]:
        """ドキュメントを処理して知識エントリのリストを生成"""
        pass

    @property
    @abstractmethod
    def supported_extensions(self) -> list[str]:
        """サポートするファイル拡張子のリスト"""
        pass


class KnowledgeBase:
    """知識ベース管理クラス"""

    def __init__(
        self,
        storage_dir: str = "knowledge_storage",
        embedding_model: Any | None = None
    ) -> None:
        """知識ベースを初期化します.

        Args:
            storage_dir: 知識ベースの保存ディレクトリ
            embedding_model: 埋め込みモデル。Noneの場合は埋め込み機能を無効化

        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.entries_file = self.storage_dir / "entries.json"
        self.embeddings_file = self.storage_dir / "embeddings.json"

        self.embedding_model = embedding_model
        self.processors: dict[DocumentType, DocumentProcessorInterface] = {}
        self.entries: dict[str, KnowledgeEntry] = {}

        # 既存の知識を読み込み
        self._load_knowledge()

        logger.info(f"KnowledgeBase initialized: {self.storage_dir}")

    def register_processor(
        self,
        document_type: DocumentType,
        processor: DocumentProcessorInterface
    ) -> None:
        """ドキュメントプロセッサーを登録"""
        self.processors[document_type] = processor
        logger.info(f"Registered processor for {document_type.value}")

    def add_document(
        self,
        file_path: str | Path,
        document_type: DocumentType | None = None
    ) -> list[str]:
        """ドキュメントを知識ベースに追加"""
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        # ドキュメントタイプを自動判定
        if document_type is None:
            document_type = self._detect_document_type(file_path)

        # 適切なプロセッサーを取得
        processor = self.processors.get(document_type)
        if not processor:
            raise ValueError(f"No processor registered for {document_type.value}")

        # ドキュメントを処理
        try:
            entries = processor.process(file_path)
            added_ids = []

            for entry in entries:
                # エンベディングを生成
                if self.embedding_model:
                    entry.embedding = self._generate_embedding(entry.content)

                # 知識ベースに追加
                self.entries[entry.id] = entry
                added_ids.append(entry.id)

            # 保存
            self._save_knowledge()

            logger.info(f"Added {len(entries)} entries from {file_path}")
            return added_ids

        except Exception as e:
            logger.error(f"Failed to process document {file_path}: {e}")
            raise

    def search(
        self,
        query: str,
        limit: int = 10,
        document_type: DocumentType | None = None
    ) -> list[KnowledgeEntry]:
        """知識を検索"""
        if self.embedding_model:
            # エンベディングベースの検索
            return self._search_by_embedding(query, limit, document_type)
        # キーワードベースの検索
        return self._search_by_keywords(query, limit, document_type)

    def _search_by_keywords(
        self,
        query: str,
        limit: int,
        document_type: DocumentType | None = None
    ) -> list[KnowledgeEntry]:
        """キーワードベースの検索"""
        keywords = query.lower().split()
        scored_entries = []

        for entry in self.entries.values():
            if document_type and entry.document_type != document_type:
                continue

            # スコア計算
            score = 0
            content_lower = entry.content.lower()
            title_lower = entry.title.lower()

            for keyword in keywords:
                # タイトルでの一致は高スコア
                if keyword in title_lower:
                    score += 3
                # コンテンツでの一致
                if keyword in content_lower:
                    score += content_lower.count(keyword)

            if score > 0:
                scored_entries.append((score, entry))

        # スコア順でソート
        scored_entries.sort(key=lambda x: x[0], reverse=True)

        return [entry for _, entry in scored_entries[:limit]]

    def _search_by_embedding(
        self,
        query: str,
        limit: int,
        document_type: DocumentType | None = None
    ) -> list[KnowledgeEntry]:
        """エンベディングベースの検索"""
        # クエリのエンベディングを生成
        query_embedding = self._generate_embedding(query)

        if not query_embedding:
            return self._search_by_keywords(query, limit, document_type)

        scored_entries = []

        for entry in self.entries.values():
            if document_type and entry.document_type != document_type:
                continue

            if not entry.embedding:
                continue

            # コサイン類似度を計算
            similarity = self._cosine_similarity(query_embedding, entry.embedding)
            scored_entries.append((similarity, entry))

        # 類似度順でソート
        scored_entries.sort(key=lambda x: x[0], reverse=True)

        return [entry for _, entry in scored_entries[:limit]]

    def _generate_embedding(self, text: str) -> list[float] | None:
        """テキストのエンベディングを生成"""
        if not self.embedding_model:
            return None

        try:
            # OpenAI Embeddings API を使用する場合の例
            # 実際の実装は使用するモデルに依存
            response = self.embedding_model.embed_query(text)
            return response
        except Exception as e:
            logger.warning(f"Failed to generate embedding: {e}")
            return None

    def _cosine_similarity(self, vec1: list[float], vec2: list[float]) -> float:
        """コサイン類似度を計算"""
        import math

        dot_product = sum(a * b for a, b in zip(vec1, vec2, strict=False))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(a * a for a in vec2))

        if magnitude1 == 0 or magnitude2 == 0:
            return 0

        return dot_product / (magnitude1 * magnitude2)

    def _detect_document_type(self, file_path: Path) -> DocumentType:
        """ファイル拡張子からドキュメントタイプを判定"""
        extension = file_path.suffix.lower()

        if extension == '.pdf':
            return DocumentType.PDF
        if extension in ['.py', '.js', '.ts', '.jsx', '.tsx', '.java', '.cpp', '.c', '.h']:
            return DocumentType.CODE
        if extension in ['.md', '.markdown']:
            return DocumentType.MARKDOWN
        if extension in ['.xlsx', '.xls']:
            return DocumentType.EXCEL
        if extension in ['.docx', '.doc']:
            return DocumentType.WORD
        return DocumentType.TEXT

    def _generate_entry_id(self, content: str, source_path: str) -> str:
        """エントリのIDを生成"""
        hash_input = f"{content[:100]}{source_path}".encode()
        return hashlib.md5(hash_input).hexdigest()

    def _load_knowledge(self) -> None:
        """保存された知識を読み込み"""
        if self.entries_file.exists():
            try:
                with open(self.entries_file, encoding='utf-8') as f:
                    entries_data = json.load(f)

                for entry_data in entries_data:
                    entry_data['document_type'] = DocumentType(entry_data['document_type'])
                    entry_data['created_at'] = datetime.fromisoformat(entry_data['created_at'])
                    entry_data['updated_at'] = datetime.fromisoformat(entry_data['updated_at'])

                    entry = KnowledgeEntry(**entry_data)
                    self.entries[entry.id] = entry

                logger.info(f"Loaded {len(self.entries)} knowledge entries")

            except Exception as e:
                logger.error(f"Failed to load knowledge entries: {e}")

    def _save_knowledge(self) -> None:
        """知識を保存"""
        try:
            entries_data = [entry.to_dict() for entry in self.entries.values()]

            with open(self.entries_file, 'w', encoding='utf-8') as f:
                json.dump(entries_data, f, ensure_ascii=False, indent=2)

            logger.debug(f"Saved {len(self.entries)} knowledge entries")

        except Exception as e:
            logger.error(f"Failed to save knowledge entries: {e}")

    def get_entry(self, entry_id: str) -> KnowledgeEntry | None:
        """IDでエントリを取得"""
        return self.entries.get(entry_id)

    def remove_entry(self, entry_id: str) -> bool:
        """エントリを削除"""
        if entry_id in self.entries:
            del self.entries[entry_id]
            self._save_knowledge()
            logger.info(f"Removed knowledge entry: {entry_id}")
            return True
        return False

    def list_entries(
        self,
        document_type: DocumentType | None = None
    ) -> list[KnowledgeEntry]:
        """エントリのリストを取得"""
        if document_type:
            return [entry for entry in self.entries.values()
                   if entry.document_type == document_type]
        return list(self.entries.values())

    def get_stats(self) -> dict[str, Any]:
        """知識ベースの統計情報を取得"""
        stats = {
            "total_entries": len(self.entries),
            "by_type": {},
            "storage_dir": str(self.storage_dir)
        }

        for entry in self.entries.values():
            doc_type = entry.document_type.value
            stats["by_type"][doc_type] = stats["by_type"].get(doc_type, 0) + 1

        return stats
