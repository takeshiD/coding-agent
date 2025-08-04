"""PDF処理プロセッサー

PDFファイルからテキストを抽出し、知識エントリを生成します。
"""

from datetime import datetime
from pathlib import Path

from loguru import logger

from .knowledge_base import DocumentProcessorInterface, DocumentType, KnowledgeEntry

try:
    import PyPDF2
    from pypdf import PdfReader
except ImportError:
    PyPDF2 = None
    PdfReader = None
    logger.warning("PDF processing libraries not available. Install PyPDF2 and pypdf.")


class PDFProcessor(DocumentProcessorInterface):
    """PDF処理プロセッサー"""

    def __init__(self, chunk_size: int = 1000, overlap: int = 200) -> None:
        """PDFプロセッサーを初期化します.

        Args:
            chunk_size: テキストチャンクのサイズ（文字数）
            overlap: チャンク間のオーバーラップ（文字数）

        Raises:
            ImportError: PyPDF2またはpypdfパッケージが見つからない場合

        """
        self.chunk_size = chunk_size
        self.overlap = overlap

        if PyPDF2 is None or PdfReader is None:
            raise ImportError("PDF processing requires PyPDF2 and pypdf packages")

    def process(self, file_path: Path) -> list[KnowledgeEntry]:
        """PDFファイルを処理"""
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        try:
            # PDFからテキストを抽出
            text_content = self._extract_text(file_path)

            if not text_content.strip():
                logger.warning(f"No text extracted from PDF: {file_path}")
                return []

            # テキストをチャンクに分割
            chunks = self._split_text(text_content)

            # 知識エントリを生成
            entries = []
            for i, chunk in enumerate(chunks):
                entry_id = self._generate_entry_id(chunk, str(file_path), i)

                entry = KnowledgeEntry(
                    id=entry_id,
                    title=f"{file_path.stem} - Part {i+1}",
                    content=chunk,
                    document_type=DocumentType.PDF,
                    source_path=str(file_path),
                    metadata={
                        "page_range": self._estimate_page_range(i, chunks),
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                        "file_size": file_path.stat().st_size,
                        "original_filename": file_path.name
                    },
                    created_at=datetime.now(),
                    updated_at=datetime.now()
                )
                entries.append(entry)

            logger.info(f"Processed PDF {file_path}: {len(entries)} chunks")
            return entries

        except Exception as e:
            logger.error(f"Failed to process PDF {file_path}: {e}")
            raise

    def _extract_text(self, file_path: Path) -> str:
        """PDFからテキストを抽出"""
        text_content = ""

        try:
            # pypdfを試す
            if PdfReader is None:
                raise ImportError("PdfReader not available")
            reader = PdfReader(str(file_path))
            for page in reader.pages:
                text_content += page.extract_text() + "\n"

        except Exception as e:
            logger.warning(f"pypdf failed, trying PyPDF2: {e}")

            try:
                # PyPDF2をフォールバックとして使用
                if PyPDF2 is None:
                    raise ImportError("PyPDF2 not available")
                with open(file_path, 'rb') as file:
                    reader = PyPDF2.PdfReader(file)
                    for page in reader.pages:
                        text_content += page.extract_text() + "\n"

            except Exception as e2:
                logger.error(f"Both PDF libraries failed: {e2}")
                raise

        return text_content.strip()

    def _split_text(self, text: str) -> list[str]:
        """テキストをチャンクに分割"""
        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            if end >= len(text):
                # 最後のチャンク
                chunks.append(text[start:])
                break

            # 単語境界で分割を試みる
            split_point = self._find_split_point(text, start, end)
            chunks.append(text[start:split_point])

            # オーバーラップを考慮して次の開始位置を設定
            start = split_point - self.overlap
            if start < 0:
                start = split_point

        return chunks

    def _find_split_point(self, text: str, start: int, end: int) -> int:
        """適切な分割位置を見つける"""
        # 段落境界を探す
        paragraph_break = text.rfind('\n\n', start, end)
        if paragraph_break > start:
            return paragraph_break

        # 文境界を探す
        sentence_end = text.rfind('.', start, end)
        if sentence_end > start and sentence_end < end - 50:  # 末尾に近すぎない
            return sentence_end + 1

        # 単語境界を探す
        word_boundary = text.rfind(' ', start, end)
        if word_boundary > start:
            return word_boundary

        # どうしても見つからない場合は指定位置で分割
        return end

    def _estimate_page_range(self, chunk_index: int, chunks: list[str]) -> str:
        """チャンクのページ範囲を推定"""
        # 簡単な推定（実際のページ数は正確でない可能性があります）
        total_chunks = len(chunks)
        if total_chunks == 1:
            return "1-"

        estimated_pages_per_chunk = max(1, 20 // total_chunks)  # 20ページと仮定
        start_page = chunk_index * estimated_pages_per_chunk + 1
        end_page = (chunk_index + 1) * estimated_pages_per_chunk

        return f"{start_page}-{end_page}"

    def _generate_entry_id(self, content: str, file_path: str, chunk_index: int) -> str:
        """エントリIDを生成"""
        import hashlib
        hash_input = f"{content[:50]}{file_path}{chunk_index}".encode()
        return hashlib.md5(hash_input).hexdigest()

    @property
    def supported_extensions(self) -> list[str]:
        """サポートするファイル拡張子"""
        return ['.pdf']


class PDFMetadataExtractor:
    """PDF メタデータ抽出ヘルパー"""

    @staticmethod
    def extract_metadata(file_path: Path) -> dict:
        """PDFメタデータを抽出"""
        metadata = {}

        try:
            if PdfReader:
                reader = PdfReader(str(file_path))

                if reader.metadata:
                    metadata.update({
                        'title': reader.metadata.get('/Title', ''),
                        'author': reader.metadata.get('/Author', ''),
                        'subject': reader.metadata.get('/Subject', ''),
                        'creator': reader.metadata.get('/Creator', ''),
                        'producer': reader.metadata.get('/Producer', ''),
                        'creation_date': reader.metadata.get('/CreationDate', ''),
                        'modification_date': reader.metadata.get('/ModDate', '')
                    })

                metadata['page_count'] = len(reader.pages)

        except Exception as e:
            logger.warning(f"Failed to extract PDF metadata from {file_path}: {e}")

        return metadata
