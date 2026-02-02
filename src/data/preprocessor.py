"""
Text preprocessing utilities for length prediction.
"""

import re
from typing import List, Optional, Tuple
from transformers import PreTrainedTokenizer


class TextPreprocessor:
    """
    Preprocessor for input prompts.
    """

    def __init__(
        self,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        max_length: int = 8192,
        truncation_strategy: str = "right"
    ):
        """
        Initialize preprocessor.

        Args:
            tokenizer: Optional tokenizer for token counting
            max_length: Maximum sequence length
            truncation_strategy: "right", "left", or "middle"
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.truncation_strategy = truncation_strategy

    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.

        Args:
            text: Input text

        Returns:
            Cleaned text
        """
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)

        # Remove control characters (except newlines)
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

        return text.strip()

    def truncate(
        self,
        text: str,
        max_length: Optional[int] = None
    ) -> str:
        """
        Truncate text to maximum length.

        Args:
            text: Input text
            max_length: Maximum length (uses default if None)

        Returns:
            Truncated text
        """
        max_length = max_length or self.max_length

        if self.tokenizer is None:
            # Character-based truncation
            if len(text) <= max_length:
                return text

            if self.truncation_strategy == "right":
                return text[:max_length]
            elif self.truncation_strategy == "left":
                return text[-max_length:]
            else:  # middle
                half = max_length // 2
                return text[:half] + "..." + text[-(max_length - half - 3):]
        else:
            # Token-based truncation
            tokens = self.tokenizer.encode(text, add_special_tokens=False)

            if len(tokens) <= max_length:
                return text

            if self.truncation_strategy == "right":
                tokens = tokens[:max_length]
            elif self.truncation_strategy == "left":
                tokens = tokens[-max_length:]
            else:  # middle
                half = max_length // 2
                tokens = tokens[:half] + tokens[-(max_length - half):]

            return self.tokenizer.decode(tokens)

    def process(self, text: str) -> str:
        """
        Full preprocessing pipeline.

        Args:
            text: Input text

        Returns:
            Preprocessed text
        """
        text = self.clean_text(text)
        text = self.truncate(text)
        return text

    def process_batch(self, texts: List[str]) -> List[str]:
        """Process a batch of texts."""
        return [self.process(text) for text in texts]

    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text.

        Args:
            text: Input text

        Returns:
            Token count
        """
        if self.tokenizer is None:
            # Rough estimate: 1 token ≈ 4 characters
            return len(text) // 4
        return len(self.tokenizer.encode(text))


def detect_prompt_type(text: str) -> str:
    """
    Detect the type of prompt for analysis.

    Args:
        text: Input prompt

    Returns:
        Prompt type identifier
    """
    text_lower = text.lower()

    # Check for common instruction patterns
    if any(x in text_lower for x in ["write", "create", "compose", "generate"]):
        return "generation"
    elif any(x in text_lower for x in ["explain", "describe", "what is", "why"]):
        return "explanation"
    elif any(x in text_lower for x in ["summarize", "summary", "tldr"]):
        return "summarization"
    elif any(x in text_lower for x in ["translate", "translation"]):
        return "translation"
    elif any(x in text_lower for x in ["code", "function", "implement", "program"]):
        return "coding"
    elif any(x in text_lower for x in ["list", "enumerate", "give me"]):
        return "listing"
    elif "?" in text:
        return "question"
    else:
        return "general"


def extract_instruction_context(text: str) -> Tuple[str, str]:
    """
    Extract instruction and context from a prompt.

    Args:
        text: Full prompt text

    Returns:
        Tuple of (instruction, context)
    """
    # Common separators
    separators = [
        "\n\n",
        "\nContext:",
        "\nInput:",
        "\nText:",
        "###",
        "---"
    ]

    for sep in separators:
        if sep in text:
            parts = text.split(sep, 1)
            if len(parts) == 2:
                return parts[0].strip(), parts[1].strip()

    # If no separator found, try to split on first newline
    if "\n" in text:
        parts = text.split("\n", 1)
        if len(parts[0]) < 200:  # Reasonable instruction length
            return parts[0].strip(), parts[1].strip()

    return text, ""


def estimate_output_complexity(text: str) -> float:
    """
    Estimate the complexity of expected output.

    Higher values suggest longer outputs.

    Args:
        text: Input prompt

    Returns:
        Complexity score (0-1)
    """
    score = 0.5  # Base score

    text_lower = text.lower()

    # Length indicators
    if any(x in text_lower for x in ["detailed", "comprehensive", "thorough"]):
        score += 0.2
    if any(x in text_lower for x in ["brief", "short", "concise", "simple"]):
        score -= 0.2

    # Task type indicators
    if "essay" in text_lower or "article" in text_lower:
        score += 0.3
    if "tweet" in text_lower or "headline" in text_lower:
        score -= 0.3

    # Explicit length hints
    import re
    word_count_match = re.search(r'(\d+)\s*words?', text_lower)
    if word_count_match:
        word_count = int(word_count_match.group(1))
        # Normalize to 0-1 range (assuming max 2000 words)
        score = min(word_count / 2000, 1.0)

    return max(0, min(1, score))
