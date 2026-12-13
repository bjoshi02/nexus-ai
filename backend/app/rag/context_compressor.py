import re


class ContextCompressor:

    STOP_WORDS = frozenset({
        "a", "an", "the", "is", "are",
        "was", "were", "be", "been",
        "being", "of", "to", "in", "on",
        "at", "for", "from", "by", "with",
        "and", "or", "as", "it", "its",
        "this", "that", "these", "those",
        "what", "which", "who", "when",
        "where", "why", "how", "do",
        "does", "did", "can", "could",
        "would", "should", "i", "me",
        "my", "you", "your",
    })

    def __init__(
        self,
        max_sentences: int = 3,
        neighbor_window: int = 1,
        min_sentences_to_compress: int = 4,
    ):

        if max_sentences <= 0:
            raise ValueError(
                "max_sentences must be positive"
            )

        if neighbor_window < 0:
            raise ValueError(
                "neighbor_window cannot be negative"
            )

        if min_sentences_to_compress <= 0:
            raise ValueError(
                "min_sentences_to_compress must be positive"
            )

        self.max_sentences = max_sentences
        self.neighbor_window = neighbor_window
        self.min_sentences_to_compress = (
            min_sentences_to_compress
        )

    def _tokenize(
        self,
        text: str,
    ) -> set[str]:

        words = re.findall(
            r"\b\w+\b",
            text.casefold(),
        )

        return {
            word
            for word in words
            if word not in self.STOP_WORDS
        }

    @staticmethod
    def _split_sentences(
        content: str,
    ) -> list[str]:

        sentences = re.split(
            r"(?<=[.!?])\s+|\n+",
            content.strip(),
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    def _score_sentence(
        self,
        sentence: str,
        query_terms: set[str],
    ) -> float:

        if not query_terms:
            return 0.0

        sentence_terms = self._tokenize(
            sentence
        )

        matched_terms = (
            sentence_terms & query_terms
        )

        return (
            len(matched_terms)
            / len(query_terms)
        )

    def compress(
        self,
        query: str,
        content: str,
    ) -> str:

        if not query.strip() or not content.strip():
            return content

        sentences = self._split_sentences(
            content
        )

        if (
            len(sentences)
            < self.min_sentences_to_compress
        ):
            return content

        query_terms = self._tokenize(query)

        if not query_terms:
            return content

        scored_sentences = [
            (
                index,
                self._score_sentence(
                    sentence,
                    query_terms,
                ),
            )
            for index, sentence in enumerate(
                sentences
            )
        ]

        ranked_sentences = sorted(
            scored_sentences,
            key=lambda item: (
                -item[1],
                item[0],
            ),
        )

        relevant_indices = [
            index
            for index, score in ranked_sentences
            if score > 0
        ][:self.max_sentences]

        # Conservative fallback.
        if not relevant_indices:
            return content

        selected_indices = set()

        for index in relevant_indices:

            start = max(
                0,
                index - self.neighbor_window,
            )

            end = min(
                len(sentences),
                index + self.neighbor_window + 1,
            )

            selected_indices.update(
                range(start, end)
            )

        if len(selected_indices) == len(sentences):
            return content

        compressed = "\n".join(
            sentences[index]
            for index in sorted(selected_indices)
        )

        return compressed or content