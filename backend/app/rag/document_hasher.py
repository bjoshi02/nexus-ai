
import hashlib

from pathlib import Path


class DocumentHasher:

    @staticmethod
    def hash_bytes(content: bytes) -> str:

        return hashlib.sha256(
            content
        ).hexdigest()

    @staticmethod
    def hash_file(file_path: str) -> str:

        hasher = hashlib.sha256()

        with Path(file_path).open("rb") as file:

            while block := file.read(65536):

                hasher.update(block)

        return hasher.hexdigest()


document_hasher = DocumentHasher()
