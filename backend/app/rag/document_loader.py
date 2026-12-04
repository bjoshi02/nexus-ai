from pathlib import Path

from pypdf import PdfReader
from docx import Document as WordDocument

from backend.app.models.document import Document


class DocumentLoader:

    def load(self, file_path: str) -> list[Document]:

        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(file_path)

        extension = path.suffix.lower()

        if extension == ".txt":
            return self._load_txt(path)

        elif extension == ".pdf":
            return self._load_pdf(path)

        elif extension == ".docx":
            return self._load_docx(path)

        raise ValueError(
            f"Unsupported file type: {extension}"
        )

    def _load_txt(self, path: Path) -> list[Document]:

        content = path.read_text(encoding="utf-8")

        return [
            Document(
                content=content,
                source=path.name
            )
        ] if content.strip() else []

    def _load_pdf(self, path: Path) -> list[Document]:

        reader = PdfReader(path)
        documents = []

        for index, page in enumerate(reader.pages):

            content = page.extract_text() or ""

            if content.strip():

                documents.append(
                    Document(
                        content=content,
                        source=path.name,
                        page_number=index + 1
                    )
                )

        return documents

    def _load_docx(self, path: Path) -> list[Document]:

        doc = WordDocument(path)

        parts = [
            paragraph.text
            for paragraph in doc.paragraphs
            if paragraph.text.strip()
        ]

        for table in doc.tables:
            for row in table.rows:
                parts.append(
                    " | ".join(
                        cell.text for cell in row.cells
                    )
                )

        content = "\n".join(parts)

        return [
            Document(
                content=content,
                source=path.name
            )
        ] if content.strip() else []


document_loader = DocumentLoader()
