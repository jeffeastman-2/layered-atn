"""Shared parse state and processor contract, independent of the executor."""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Protocol, Tuple

from latn.lexer.hypothesis import TokenizationHypothesis
from latn.lexer.scene_adapter import GroundedEntity, SceneAdapter
from latn.lexer.vector_space import VectorSpace
from latn.pos.noun_phrase import NounPhrase
from latn.pos.prepositional_phrase import PrepositionalPhrase
from latn.pos.question_phrase import QuestionPhrase
from latn.pos.sentence_phrase import SentencePhrase
from latn.pos.verb_phrase import VerbPhrase


@dataclass
class Layer2GroundingResult:
    """Result of Layer 2 semantic grounding operation."""
    success: bool
    confidence: float
    resolved_objects: List[GroundedEntity] = None  # Changed to list to support plural pronouns
    grounded_noun_phrase: Optional[NounPhrase] = None  # The NP with grounding info added
    description: str = ""
    alternative_matches: List[Tuple[float, GroundedEntity]] = None

    def __post_init__(self):
        if self.resolved_objects is None:
            self.resolved_objects = []
        if self.alternative_matches is None:
            self.alternative_matches = []


@dataclass
class Layer3GroundingResult:
    """Result of Layer 3 semantic grounding operation."""
    success: bool
    confidence: float
    resolved_object: Optional[VectorSpace] = None
    description: str = ""
    alternative_matches: List[Tuple[float, VectorSpace]] = None

    def __post_init__(self):
        if self.alternative_matches is None:
            self.alternative_matches = []


@dataclass
class Layer4GroundingResult:
    """Result of Layer 4 semantic grounding operation."""
    success: bool
    confidence: float
    description: str = ""


@dataclass
class Layer5GroundingResult:
    """Result of Layer 5 semantic grounding operation."""
    success: bool
    confidence: float
    executed_actions: List[str]
    scene_changes: List[str]
    description: str = ""


# Public compatibility records. Keep the original constructors, field order
# and nested access for hosts that call execute_layer1 through execute_layer5.
@dataclass
class Layer1Result:
    """Result of Layer 1 execution (lexical tokenization)."""
    hypotheses: List[TokenizationHypothesis]
    success: bool
    confidence: float
    description: str = ""


@dataclass
class Layer2Result:
    """Result of Layer 2 execution (NP tokenization + grounding)."""
    layer1_result: Layer1Result
    hypotheses: List[TokenizationHypothesis]
    noun_phrases: List[NounPhrase]
    grounding_results: List[Layer2GroundingResult]
    success: bool
    confidence: float
    description: str = ""


@dataclass
class Layer3Result:
    """Result of Layer 3 execution (PP tokenization + grounding)."""
    layer2_result: Layer2Result
    hypotheses: List[TokenizationHypothesis]
    prepositional_phrases: List[PrepositionalPhrase]
    grounding_results: List[Layer3GroundingResult]
    success: bool
    confidence: float
    description: str = ""


@dataclass
class Layer4Result:
    """Result of Layer 4 execution (VP tokenization + execution)."""
    layer3_result: Layer3Result
    hypotheses: List[TokenizationHypothesis]
    verb_phrases: List[VerbPhrase]
    grounding_results: List[Layer4GroundingResult]
    success: bool
    confidence: float
    description: str = ""


@dataclass
class Layer5Result:
    """Result of Layer 5 execution (sentence tokenization + execution)."""
    layer4_result: Layer4Result
    hypotheses: List[TokenizationHypothesis]
    sentence_phrases: List[SentencePhrase]
    grounding_results: List[Layer5GroundingResult]
    success: bool
    confidence: float
    description: str = ""
    # Interrogative parses from the parallel SQ pass (empty for statements/
    # commands). The host reads these to answer questions; the declarative SP
    # path above is unaffected either way.
    question_phrases: List["QuestionPhrase"] = field(default_factory=list)


class LayerProcessor(Protocol):
    """Process newly tokenized alternatives in place, without executing actions."""

    def process(self, result: "LayerResult", *, ground: bool) -> None:
        ...


@dataclass(frozen=True)
class LayerSpec:
    number: int
    atn_builder: Callable
    phrase_type: type
    result_field: str
    label: str
    record_type: type
    processor_type: Callable[[Optional[SceneAdapter]], LayerProcessor]


@dataclass
class LayerResult:
    """One parse in progress. Phrase lists describe their producing layers.

    History retains each layer's alternatives in order. As in the original
    nested API, tokens and live scene references can be shared across layers.
    """
    hypotheses: List[TokenizationHypothesis] = field(default_factory=list)
    success: bool = True
    confidence: float = 0.0
    description: str = ""
    sentence: str = ""
    layer: int = 0
    noun_phrases: List[NounPhrase] = field(default_factory=list)
    prepositional_phrases: List[PrepositionalPhrase] = field(default_factory=list)
    verb_phrases: List[VerbPhrase] = field(default_factory=list)
    sentence_phrases: List[SentencePhrase] = field(default_factory=list)
    question_phrases: List[QuestionPhrase] = field(default_factory=list)
    grounding_results: list = field(default_factory=list)
    history: dict[int, object] = field(default_factory=dict, repr=False)

    @property
    def hypothesis_history(self) -> dict[int, List[TokenizationHypothesis]]:
        return {number: record.hypotheses for number, record in self.history.items()}

    def collect_phrases(self, spec: LayerSpec) -> list:
        """Keep each surviving alternative's phrases, including repeated occurrences."""
        phrases = [
            phrase
            for hypothesis in self.hypotheses
            for phrase in hypothesis.get_phrases(spec.phrase_type)
        ]
        setattr(self, spec.result_field, phrases)
        return phrases

    def record(self, spec: Optional[LayerSpec] = None):
        """Keep one per-layer record, also used by the legacy entry points."""
        self.layer = spec.number if spec else 1
        common = dict(hypotheses=list(self.hypotheses), success=self.success,
                      confidence=self.confidence, description=self.description)
        if spec is None:
            record = Layer1Result(**common)
        else:
            if self.layer == 5:
                common["question_phrases"] = self.question_phrases
            record = spec.record_type(
                self.history[self.layer - 1],
                grounding_results=self.grounding_results,
                **{spec.result_field: getattr(self, spec.result_field)},
                **common,
            )
        self.history[self.layer] = record

    def fail(self, description: str):
        self.success = False
        self.hypotheses = []
        self.confidence = 0.0
        self.description = description
