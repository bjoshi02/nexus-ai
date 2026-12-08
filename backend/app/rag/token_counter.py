
import tiktoken


class TokenCounter:

    def __init__(
        self,
        encoding_name: str = "cl100k_base"
    ):

        self.encoding = tiktoken.get_encoding(
            encoding_name
        )

    def encode(self, text: str) -> list[int]:

        return self.encoding.encode_ordinary(text)

    def decode(self, tokens: list[int]) -> str:

        return self.encoding.decode(tokens)

    def count(self, text: str) -> int:

        return len(self.encode(text))


token_counter = TokenCounter()
