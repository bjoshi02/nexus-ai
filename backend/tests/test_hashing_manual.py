from backend.app.rag.document_hasher import (
    document_hasher
)


def main():

    first = b"Employees receive 24 annual leaves."
    second = b"Employees receive 24 annual leaves."
    third = b"Employees receive 25 annual leaves."

    hash1 = document_hasher.hash_bytes(first)
    hash2 = document_hasher.hash_bytes(second)
    hash3 = document_hasher.hash_bytes(third)

    print("Hash 1:", hash1)
    print("Hash 2:", hash2)
    print("Hash 3:", hash3)

    assert hash1 == hash2
    assert hash1 != hash3
    assert len(hash1) == 64

    print("All hashing assertions passed.")


if __name__ == "__main__":
    main()