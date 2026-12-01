"""Source units and one shared budget tokenizer for all retrieval models."""
import re

UNIT = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def units(text):
    return [(m.start(), m.end()) for m in UNIT.finditer(text)]


class Counter:
    def __init__(self, name="lexical"):
        self.name = name
        self.encoding = None
        if name != "lexical":
            import tiktoken
            self.encoding = tiktoken.get_encoding(name)

    def count(self, text):
        if self.encoding is not None:
            return len(self.encoding.encode(text, disallowed_special=()))
        return len(units(text))

    def context(self, texts):
        # Separators count toward the same context allowance as document text.
        return self.count("\n\n".join(texts))

    def prefix(self, text, existing, budget):
        # Exact search, rather than assuming tokenizer lengths are monotonic.
        # Cut only at source-unit ends so evidence offsets stay valid.
        for _, end in reversed(units(text)):
            if self.context(existing + [text[:end]]) <= budget:
                return text[:end], end
        return "", 0
