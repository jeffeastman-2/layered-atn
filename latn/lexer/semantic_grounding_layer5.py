#!/usr/bin/env python3
"""
LATN Layer 5 Semantic Grounding

The active host policy filters sentence hypotheses. Actions stay with the host.
"""

from typing import List, Optional
from latn.lexer.layer_result import LayerResult, Layer5GroundingResult

from latn.pos.conjunction_phrase import ConjunctionPhrase
from latn.pos.sentence_phrase import SentencePhrase
from latn.lexer.scene_adapter import SceneAdapter
from latn.lexer.hypothesis import TokenizationHypothesis


class Layer5SemanticGrounder:
    """Semantic grounding for LATN Layer 5 Sentence tokens.

    Layer 5 evaluates the hypotheses to reject those that are not well-formed
    or do not align with the current scene context.
    """

    def __init__(self, scene_model: Optional[SceneAdapter]):
        self.scene_model = scene_model

    def process(self, result: LayerResult, *, ground: bool) -> None:
        if ground:
            result.hypotheses = self.ground_layer5(result.hypotheses)

    def ground_layer5(self, hypotheses: List[TokenizationHypothesis]) -> List[TokenizationHypothesis]:
        """Apply grounding to hypotheses following the pattern of other layers.
        
        Args:
            hypotheses: Input hypotheses to ground

        Returns:
            List of grounded hypotheses.
        """
        if not hypotheses:
            return []

        from latn.lexer.sp_policy import get_active_sp_policy
        policy = get_active_sp_policy()
        grounded_hypotheses = []

        for hypothesis in hypotheses:
            # Extract the sentence phrases this hypothesis produced, and note
            # whether EVERY token folded into one (no leftover non-SP tokens).
            # The keep/reject verdict belongs to the active SP policy:
            # A host policy may demand full coverage;
            # PermissiveSPPolicy keeps any hypothesis with >= 1 SP.
            sentence_phrases = []
            all_tokens_are_sp = True
            for token in hypothesis.tokens:
                sp = token.phrase if hasattr(token, 'phrase') else None
                if sp and isinstance(sp, SentencePhrase):
                    sentence_phrases.append(sp)
                elif sp and isinstance(sp, ConjunctionPhrase) and \
                        all(isinstance(p, SentencePhrase) for p in sp.phrases):
                    sentence_phrases.extend(sp.phrases)
                else:
                    all_tokens_are_sp = False
            if policy.accept_hypothesis(sentence_phrases, all_tokens_are_sp):
                grounded_hypotheses.append(hypothesis)

        return grounded_hypotheses

    @staticmethod
    def extract_sentence_phrases(hypothesis: TokenizationHypothesis) -> List[SentencePhrase]:
        """Compatibility wrapper for direct phrase extraction."""
        return hypothesis.get_phrases(SentencePhrase)
