"""Whole-utterance parsing for host applications."""

from dataclasses import dataclass
from typing import Optional

from latn.lexer.latn_layer_executor import LATNLayerExecutor as _Executor
from latn.lexer.scene_adapter import SceneAdapter
from latn.pos.question_phrase import QuestionPhrase
from latn.pos.sentence_phrase import SentencePhrase

__all__ = ["parse", "ParseResult"]


@dataclass
class ParseResult:
    """Final interpretations. Successful processing can yield no accepted parse."""

    sentence_phrases: list[SentencePhrase]
    question_phrases: list[QuestionPhrase]
    success: bool
    confidence: float
    error: Optional[str]


def parse(sentence: str, scene_model: Optional[SceneAdapter] = None) -> ParseResult:
    """Parse a complete utterance using the host's active lexicon and policies."""
    result = _Executor(scene_model).execute(sentence)
    return ParseResult(
        sentence_phrases=result.sentence_phrases,
        question_phrases=result.question_phrases,
        success=result.success,
        confidence=result.confidence,
        error=None if result.success else result.description,
    )
