#!/usr/bin/env python3
"""
LATN Layer Executor

This module provides layered execution entry points for the LATN system.
Each layer automatically executes all prerequisite layers, allowing clean
entry at any layer for testing and processing.

Refactored for clean separation of concerns:
- Tokenization logic → respective tokenizer modules
- Grounding logic → respective grounder modules
- Coordination logic → this executor (lightweight)
"""

from typing import List, Optional

from latn.atn.core import run_atn
from latn.atn.np import build_np_atn
from latn.atn.pp import build_pp_atn
from latn.atn.sentence import build_sentence_atn
from latn.atn.sq import build_sq_atn
from latn.atn.vp import build_vp_atn
from latn.lexer.layer_result import (
    LayerResult, LayerSpec, Layer1Result, Layer2Result, Layer3Result, Layer4Result, Layer5Result,
    Layer2GroundingResult, Layer3GroundingResult, Layer4GroundingResult, Layer5GroundingResult,
)
from latn.lexer.pp_attachment import expand_pp_attachments
from latn.lexer.token_stream import TokenStream
from latn.pos.question_phrase import QuestionPhrase
from latn.lexer.latn_tokenizer import LATNLayerTokenizer
from latn.lexer.latn_tokenizer_layer1 import latn_tokenize_layer1, TokenizationHypothesis
from latn.lexer.semantic_grounding_layer2 import Layer2SemanticGrounder
from latn.lexer.semantic_grounding_layer3 import Layer3SemanticGrounder
from latn.lexer.semantic_grounding_layer4 import Layer4SemanticGrounder
from latn.lexer.semantic_grounding_layer5 import Layer5SemanticGrounder
from latn.lexer.scene_adapter import SceneAdapter
from latn.pos.noun_phrase import NounPhrase
from latn.pos.prepositional_phrase import PrepositionalPhrase
from latn.pos.verb_phrase import VerbPhrase
from latn.pos.sentence_phrase import SentencePhrase


LAYERS = (
    LayerSpec(2, build_np_atn, NounPhrase, "noun_phrases", "noun phrases", Layer2Result, Layer2SemanticGrounder),
    LayerSpec(3, build_pp_atn, PrepositionalPhrase, "prepositional_phrases",
              "prepositional phrases", Layer3Result, Layer3SemanticGrounder),
    LayerSpec(4, build_vp_atn, VerbPhrase, "verb_phrases", "verb phrases", Layer4Result, Layer4SemanticGrounder),
    LayerSpec(5, build_sentence_atn, SentencePhrase, "sentence_phrases", "sentences", Layer5Result, Layer5SemanticGrounder),
)


class LATNLayerExecutor:
    """Coordinates execution across all LATN layers with clean delegation to grounders."""
    
    def __init__(self, scene_model: Optional[SceneAdapter] = None):
        self.update_scene_model(scene_model)

    def enumerate_hypotheses(self, hypotheses: List[TokenizationHypothesis], layer: str = ""):
        """Enumerate and print tokenization hypotheses."""
        for i, hyp in enumerate(hypotheses, 1):
            print(f"  {layer}-{i}  Tokens: {len(hyp.tokens)} | Confidence: {hyp.confidence:.3f}")
            hyp.print_tokens()

    # Retain the old helper for callers testing the search independently.
    _generate_pp_attachment_combinations = staticmethod(expand_pp_attachments)

    def execute_layer1(self, sentence: str, report=False) -> Layer1Result:
        return self.execute(sentence, 1, report=report).history[1]

    def execute_layer2(self, sentence: str, tokenize_only: bool = False, report: bool = False) -> Layer2Result:
        return self.execute(sentence, 2, tokenize_only, report).history[2]

    def execute_layer3(self, sentence: str, tokenize_only: bool = False, report: bool = False) -> Layer3Result:
        return self.execute(sentence, 3, tokenize_only, report).history[3]

    def execute_layer4(self, sentence: str, tokenize_only: bool = False, report: bool = False) -> Layer4Result:
        return self.execute(sentence, 4, tokenize_only, report).history[4]

    def execute_layer5(self, sentence: str, tokenize_only: bool = False, report: bool = False) -> Layer5Result:
        return self.execute(sentence, 5, tokenize_only, report).history[5]

    def execute(self, sentence: str, target_layer: int = 5,
                tokenize_only: bool = False, report: bool = False) -> LayerResult:
        """Run each prerequisite once and return the accumulated parse."""
        if target_layer not in range(1, 6):
            raise ValueError("target_layer must be between 1 and 5")
        result = LayerResult(sentence=sentence)
        try:
            result.hypotheses = latn_tokenize_layer1(sentence)
            if not result.hypotheses or not sentence.strip():
                result.fail(f"Layer 1 tokenization failed for: '{sentence}'")
            else:
                result.confidence = result.hypotheses[0].confidence
                result.description = (
                    f"Layer 1 tokenized '{sentence}' into {len(result.hypotheses)} hypotheses"
                )
                if report:
                    self._report(1, sentence, result.hypotheses, "tokenization")
        except Exception as error:
            result.fail(f"Layer 1 failed: {error}")
        result.record()

        for spec in LAYERS:
            if spec.number > target_layer:
                break
            result.grounding_results = []
            if not result.success:
                # Preserve the chain of failed prerequisites without rerunning them.
                result.fail(f"Layer {spec.number} failed due to Layer {result.layer} "
                            f"failure: {result.description}")
            else:
                try:
                    self._execute_layer(spec, result, tokenize_only, report)
                except Exception as error:
                    result.grounding_results = []
                    result.fail(f"Layer {spec.number} failed: {error}")
            result.record(spec)
        return result

    def _report(self, number, sentence, hypotheses, stage):
        print(f"Layer {number} {stage} produced {len(hypotheses)} hypotheses for: '{sentence}'")
        if number != 4 or stage != "grounding":
            self.enumerate_hypotheses(hypotheses, layer=f"{number}{stage[0]}")

    def _execute_layer(self, spec: LayerSpec, result: LayerResult,
                       tokenize_only: bool, report: bool):
        number = spec.number
        tokenizer = LATNLayerTokenizer(
            layer=number, atn_builder=spec.atn_builder,
            nonterminal_type_builder=spec.phrase_type,
        )
        tokens = tokenizer.latn_tokenize_layer(result.hypotheses)
        # SQ and SP both start from the VP hypotheses.
        questions = self._parse_questions(result.hypotheses) if number == 5 else []
        if report and number != 3:
            self._report(number, result.sentence, tokens, "tokenization")
        result.hypotheses = tokens
        ground = not tokenize_only and self.scene is not None
        self._processors[number].process(result, ground=ground)
        hypotheses = result.hypotheses

        if report:
            # PP tokenization includes attachment expansion.
            if number == 3:
                self._report(number, result.sentence, hypotheses, "tokenization")
            if number == 2 or ground:
                self._report(number, result.sentence, hypotheses, "grounding")

        phrases = result.collect_phrases(spec)
        # VP historically scores before policy filtering. Other layers score
        # the first surviving hypothesis, falling back to the previous score.
        scored = tokens if number == 4 else hypotheses
        score = scored[0].confidence if scored else result.confidence
        result.confidence = (result.confidence + score) / 2
        result.question_phrases = questions
        result.description = f"Layer {number} processed {len(phrases)} {spec.label}"
        if number == 2:
            result.description += f" in {len(hypotheses)} hypotheses"

    def _parse_questions(self, layer4_hypotheses) -> List[QuestionPhrase]:
        """Run the SQ ATN from the start of each layer-4 hypothesis.

        SQ is a standalone parallel pass: its start state accepts only a
        wh-word or a leading to-be, so a declarative/imperative produces no
        QuestionPhrase and this returns []. Returns one QuestionPhrase per
        hypothesis that parses as a question (best hypothesis first, mirroring
        the layer-4 ranking), so the host can take the top one.
        """
        questions: List[QuestionPhrase] = []
        for hyp in (layer4_hypotheses or []):
            tokens = list(getattr(hyp, "tokens", None) or [])
            if not tokens:
                continue
            ts = TokenStream(tokens)
            q = QuestionPhrase()
            if run_atn(*build_sq_atn(q, ts), ts, q) is not None:
                questions.append(q)
        return questions

    @property
    def scene_model(self):
        """Compatibility property for tests that expect scene_model attribute."""
        return self.scene
    
    def update_scene_model(self, scene_model: Optional[SceneAdapter]):
        """Update the scene model and reinitialize grounders."""
        self.scene = scene_model
        self._processors = {
            spec.number: spec.processor_type(scene_model) for spec in LAYERS
        }
        # Older hosts use these attributes to detect whether a scene is active.
        for number, processor in self._processors.items():
            setattr(self, f"layer{number}_grounder", processor if scene_model is not None else None)

    def get_layer_analysis(self, sentence: str, target_layer: int = 3) -> dict:
        """Get detailed analysis of layer execution for debugging/testing."""
        analysis = {
            'input': sentence,
            'target_layer': target_layer
        }
        
        history = self.execute(sentence, min(3, max(1, target_layer))).history
        for number, record in history.items():
            stats = dict(success=record.success, confidence=record.confidence,
                         description=record.description)
            if number == 1:
                stats["hypothesis_count"] = len(record.hypotheses)
            elif number == 2:
                stats["noun_phrase_count"] = len(record.noun_phrases)
                stats["grounding_count"] = len(record.grounding_results)
            else:
                stats["pp_count"] = len(record.prepositional_phrases)
            analysis[f"layer{number}"] = stats
        return analysis


def extract_sentence_phrases(layer5_hypotheses: List[TokenizationHypothesis]) -> List[SentencePhrase]:
    """Compatibility helper for callers supplying a sequence of hypotheses."""
    return [sp for h in layer5_hypotheses for sp in h.get_phrases(SentencePhrase)]


def extract_verb_phrases(hypothesis: TokenizationHypothesis) -> List[VerbPhrase]:
    """Compatibility helper for a single VP hypothesis."""
    return hypothesis.get_phrases(VerbPhrase)


def tokenize_best(sentence):
    """Tokenize a sentence using the current vocabulary."""
    hypotheses = tokenize_all(sentence)
    hypothesis = hypotheses[0] if len(hypotheses) > 0 else None
    return hypothesis

def tokenize_all(sentence):
    """Tokenize a sentence using LATN Layer 1, returning multiple hypotheses."""
    executor = LATNLayerExecutor()
    result = executor.execute_layer1(sentence)
    assert result is not None, "LATN Layer 1 tokenization failed"
    return result.hypotheses

def is_different_phrase_sequence(a, b):
    if len(a) != len(b):
        return True
    for i in range(len(a)):
        # Compare start_idx and end_idx (indices 0 and 1)
        if a[i][0] != b[i][0] or a[i][1] != b[i][1]:
            return True
        
        # For POS objects (index 2), compare by content rather than identity
        pos_a, pos_b = a[i][2], b[i][2]
        if not pos_a.equals(pos_b):
            return True              
    return False
