"""ストレージプロバイダー

データの永続化と管理のための統一インターフェースを提供します。
"""

import json
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel
from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

try:
    from agno.storage.sqlite import SqliteStorage
except ImportError:
    SqliteStorage = None
    logger.warning("agno not installed. Some features may not work.")

Base = declarative_base()


class SessionModel(Base):
    """セッションテーブルのモデル"""

    __tablename__ = "sessions"

    id = Column(String, primary_key=True)
    user_id = Column(String, nullable=True)
    context = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class ConversationModel(Base):
    """会話履歴テーブルのモデル"""

    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, nullable=False)
    role = Column(String, nullable=False)  # user, assistant, system
    content = Column(Text, nullable=False)
    metadata = Column(Text, nullable=True)  # JSON形式
    timestamp = Column(DateTime, default=datetime.utcnow)


class CodeGenerationModel(Base):
    """コード生成履歴テーブルのモデル"""

    __tablename__ = "code_generations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, nullable=False)
    prompt = Column(Text, nullable=False)
    generated_code = Column(Text, nullable=False)
    language = Column(String, nullable=True)
    framework = Column(String, nullable=True)
    file_path = Column(String, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)


class SessionData(BaseModel):
    """セッションデータのモデル"""

    id: str
    user_id: str | None = None
    context: dict[str, Any] = {}
    created_at: datetime
    updated_at: datetime


class ConversationEntry(BaseModel):
    """会話エントリのモデル"""

    session_id: str
    role: str
    content: str
    metadata: dict[str, Any] = {}
    timestamp: datetime


class CodeGeneration(BaseModel):
    """コード生成記録のモデル"""

    session_id: str
    prompt: str
    generated_code: str
    language: str | None = None
    framework: str | None = None
    file_path: str | None = None
    timestamp: datetime


class StorageProvider(ABC):
    """ストレージプロバイダーの基底クラス"""

    @abstractmethod
    async def save_session(self, session_data: SessionData) -> bool:
        """セッションを保存"""
        pass

    @abstractmethod
    async def load_session(self, session_id: str) -> SessionData | None:
        """セッションを読み込み"""
        pass

    @abstractmethod
    async def save_conversation(self, conversation: ConversationEntry) -> bool:
        """会話を保存"""
        pass

    @abstractmethod
    async def load_conversations(
        self,
        session_id: str,
        limit: int = 100
    ) -> list[ConversationEntry]:
        """会話履歴を読み込み"""
        pass

    @abstractmethod
    async def save_code_generation(self, code_gen: CodeGeneration) -> bool:
        """コード生成記録を保存"""
        pass

    @abstractmethod
    async def load_code_generations(
        self,
        session_id: str,
        limit: int = 50
    ) -> list[CodeGeneration]:
        """コード生成履歴を読み込み"""
        pass

    @abstractmethod
    def get_storage(self, session_id: str, table_name: str = "sessions") -> Any:
        """Agno用のストレージインスタンスを取得"""
        pass


class SQLiteStorageProvider(StorageProvider):
    """SQLiteベースのストレージプロバイダー"""

    def __init__(self, db_path: str = "coding_agent.db") -> None:
        """SQLiteストレージプロバイダーを初期化する."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # SQLAlchemyエンジンを作成
        self.engine = create_engine(f"sqlite:///{self.db_path}")

        # テーブル作成
        Base.metadata.create_all(self.engine)

        # セッションファクトリ
        self.SessionLocal = sessionmaker(bind=self.engine)

        logger.info(f"SQLite storage initialized: {self.db_path}")

    async def save_session(self, session_data: SessionData) -> bool:
        """セッションを保存"""
        try:
            with self.SessionLocal() as db:
                # 既存セッションをチェック
                existing = db.query(SessionModel).filter(
                    SessionModel.id == session_data.id
                ).first()

                if existing:
                    # 更新
                    existing.user_id = session_data.user_id
                    existing.context = json.dumps(session_data.context)
                    existing.updated_at = session_data.updated_at
                else:
                    # 新規作成
                    new_session = SessionModel(
                        id=session_data.id,
                        user_id=session_data.user_id,
                        context=json.dumps(session_data.context),
                        created_at=session_data.created_at,
                        updated_at=session_data.updated_at
                    )
                    db.add(new_session)

                db.commit()
                logger.debug(f"Session saved: {session_data.id}")
                return True

        except Exception as e:
            logger.error(f"Failed to save session {session_data.id}: {e}")
            return False

    async def load_session(self, session_id: str) -> SessionData | None:
        """セッションを読み込み"""
        try:
            with self.SessionLocal() as db:
                session = db.query(SessionModel).filter(
                    SessionModel.id == session_id
                ).first()

                if session:
                    return SessionData(
                        id=session.id,
                        user_id=session.user_id,
                        context=json.loads(session.context) if session.context else {},
                        created_at=session.created_at,
                        updated_at=session.updated_at
                    )
                return None

        except Exception as e:
            logger.error(f"Failed to load session {session_id}: {e}")
            return None

    async def save_conversation(self, conversation: ConversationEntry) -> bool:
        """会話を保存"""
        try:
            with self.SessionLocal() as db:
                new_conversation = ConversationModel(
                    session_id=conversation.session_id,
                    role=conversation.role,
                    content=conversation.content,
                    metadata=json.dumps(conversation.metadata),
                    timestamp=conversation.timestamp
                )
                db.add(new_conversation)
                db.commit()

                logger.debug(f"Conversation saved for session: {conversation.session_id}")
                return True

        except Exception as e:
            logger.error(f"Failed to save conversation: {e}")
            return False

    async def load_conversations(
        self,
        session_id: str,
        limit: int = 100
    ) -> list[ConversationEntry]:
        """会話履歴を読み込み"""
        try:
            with self.SessionLocal() as db:
                conversations = db.query(ConversationModel).filter(
                    ConversationModel.session_id == session_id
                ).order_by(ConversationModel.timestamp.desc()).limit(limit).all()

                results = []
                for conv in reversed(conversations):  # 時系列順に並び替え
                    metadata = json.loads(conv.metadata) if conv.metadata else {}
                    results.append(ConversationEntry(
                        session_id=conv.session_id,
                        role=conv.role,
                        content=conv.content,
                        metadata=metadata,
                        timestamp=conv.timestamp
                    ))

                logger.debug(f"Loaded {len(results)} conversations for session: {session_id}")
                return results

        except Exception as e:
            logger.error(f"Failed to load conversations for session {session_id}: {e}")
            return []

    async def save_code_generation(self, code_gen: CodeGeneration) -> bool:
        """コード生成記録を保存"""
        try:
            with self.SessionLocal() as db:
                new_code_gen = CodeGenerationModel(
                    session_id=code_gen.session_id,
                    prompt=code_gen.prompt,
                    generated_code=code_gen.generated_code,
                    language=code_gen.language,
                    framework=code_gen.framework,
                    file_path=code_gen.file_path,
                    timestamp=code_gen.timestamp
                )
                db.add(new_code_gen)
                db.commit()

                logger.debug(f"Code generation saved for session: {code_gen.session_id}")
                return True

        except Exception as e:
            logger.error(f"Failed to save code generation: {e}")
            return False

    async def load_code_generations(
        self,
        session_id: str,
        limit: int = 50
    ) -> list[CodeGeneration]:
        """コード生成履歴を読み込み"""
        try:
            with self.SessionLocal() as db:
                code_gens = db.query(CodeGenerationModel).filter(
                    CodeGenerationModel.session_id == session_id
                ).order_by(CodeGenerationModel.timestamp.desc()).limit(limit).all()

                results = []
                for cg in code_gens:
                    results.append(CodeGeneration(
                        session_id=cg.session_id,
                        prompt=cg.prompt,
                        generated_code=cg.generated_code,
                        language=cg.language,
                        framework=cg.framework,
                        file_path=cg.file_path,
                        timestamp=cg.timestamp
                    ))

                logger.debug(f"Loaded {len(results)} code generations for session: {session_id}")
                return results

        except Exception as e:
            logger.error(f"Failed to load code generations for session {session_id}: {e}")
            return []


    def get_storage(self, session_id: str, table_name: str = "sessions") -> Any:
        """Agno用のSQLiteストレージインスタンスを取得"""
        try:
            if SqliteStorage is None:
                raise ImportError("agno library not found")

            storage = SqliteStorage(
                table_name=table_name,
                db_file=str(self.db_path),
                auto_upgrade_schema=True
            )

            logger.debug(f"Created Agno SQLite storage for session: {session_id}")
            return storage

        except ImportError:
            logger.error("agno library not found. Cannot create SqliteStorage.")
            raise
        except Exception as e:
            logger.error(f"Failed to create Agno storage: {e}")
            raise


class JSONStorageProvider(StorageProvider):
    """JSONファイルベースのストレージプロバイダー（軽量版）"""

    def __init__(self, storage_dir: str = "storage") -> None:
        """JSONストレージプロバイダーを初期化する."""
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.sessions_file = self.storage_dir / "sessions.json"
        self.conversations_file = self.storage_dir / "conversations.json"
        self.code_generations_file = self.storage_dir / "code_generations.json"

        # ファイルが存在しない場合は空のJSONを作成
        for file_path in [self.sessions_file, self.conversations_file, self.code_generations_file]:
            if not file_path.exists():
                with file_path.open('w') as f:
                    json.dump({} if file_path == self.sessions_file else [], f)

        logger.info(f"JSON storage initialized: {self.storage_dir}")

    def _load_json(self, file_path: Path) -> Any:
        """JSONファイルを読み込み"""
        try:
            with file_path.open(encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load JSON from {file_path}: {e}")
            return {} if file_path == self.sessions_file else []

    def _save_json(self, file_path: Path, data: Any) -> bool:
        """JSONファイルを保存"""
        try:
            with file_path.open('w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)
            return True
        except Exception as e:
            logger.error(f"Failed to save JSON to {file_path}: {e}")
            return False

    async def save_session(self, session_data: SessionData) -> bool:
        """セッションを保存"""
        sessions = self._load_json(self.sessions_file)
        sessions[session_data.id] = session_data.dict()
        return self._save_json(self.sessions_file, sessions)

    async def load_session(self, session_id: str) -> SessionData | None:
        """セッションを読み込み"""
        sessions = self._load_json(self.sessions_file)
        session_dict = sessions.get(session_id)
        if session_dict:
            return SessionData(**session_dict)
        return None

    async def save_conversation(self, conversation: ConversationEntry) -> bool:
        """会話を保存"""
        conversations = self._load_json(self.conversations_file)
        conversations.append(conversation.dict())
        return self._save_json(self.conversations_file, conversations)

    async def load_conversations(
        self,
        session_id: str,
        limit: int = 100
    ) -> list[ConversationEntry]:
        """会話履歴を読み込み"""
        conversations = self._load_json(self.conversations_file)

        # セッションIDでフィルタリング
        session_conversations = [
            conv for conv in conversations
            if conv.get("session_id") == session_id
        ]

        # 最新順でソートしてリミット適用
        session_conversations.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        session_conversations = session_conversations[:limit]

        # 時系列順に戻す
        session_conversations.reverse()

        return [ConversationEntry(**conv) for conv in session_conversations]

    async def save_code_generation(self, code_gen: CodeGeneration) -> bool:
        """コード生成記録を保存"""
        code_generations = self._load_json(self.code_generations_file)
        code_generations.append(code_gen.dict())
        return self._save_json(self.code_generations_file, code_generations)

    async def load_code_generations(
        self,
        session_id: str,
        limit: int = 50
    ) -> list[CodeGeneration]:
        """コード生成履歴を読み込み"""
        code_generations = self._load_json(self.code_generations_file)

        # セッションIDでフィルタリング
        session_code_gens = [
            cg for cg in code_generations
            if cg.get("session_id") == session_id
        ]

        # 最新順でソートしてリミット適用
        session_code_gens.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        session_code_gens = session_code_gens[:limit]

        return [CodeGeneration(**cg) for cg in session_code_gens]


    def get_storage(self, session_id: str, table_name: str = "sessions") -> Any:
        """Agno用のJSONストレージインスタンス（代替実装）"""
        # JSONStorageProviderではAgnoのSqliteStorageを代替実装として使用
        # 実際のプロダクションではより適切な実装が必要
        logger.warning("JSONStorageProvider does not have native Agno storage support. Using fallback.")

        # フォールバック: 一時的なSQLiteストレージを作成
        try:
            if SqliteStorage is None:
                raise ImportError("agno library not found")

            temp_db_path = self.storage_dir / f"temp_{session_id}.db"
            storage = SqliteStorage(
                table_name=table_name,
                db_file=str(temp_db_path),
                auto_upgrade_schema=True
            )

            logger.debug(f"Created fallback SQLite storage for session: {session_id}")
            return storage

        except ImportError:
            logger.error("agno library not found. Cannot create fallback storage.")
            raise
        except Exception as e:
            logger.error(f"Failed to create fallback storage: {e}")
            raise
