"""Direct syntax views retain order, alternatives and the original parse."""

import pytest

from latn.lexer.grounding_promise import GroundingPromise
from latn.lexer.hypothesis import TokenizationHypothesis
from latn.lexer.latn_layer_executor import LATNLayerExecutor
from latn.lexer.vector_space import VectorSpace
from latn.pos.conjunction_phrase import ConjunctionPhrase
from latn.pos.noun_phrase import NounPhrase
from latn.pos.prepositional_phrase import PrepositionalPhrase
from latn.pos.sentence_phrase import SentencePhrase
from latn.pos.verb_phrase import VerbPhrase
from tests.latn.support import TestSceneAdapter


@pytest.mark.parametrize("phrase_type", [NounPhrase, PrepositionalPhrase, VerbPhrase, SentencePhrase])
def test_direct_coordination_retains_identity_and_duplicates(phrase_type):
    first, second = phrase_type(), phrase_type()
    conjunction = VectorSpace()
    conjunction.word = "or"
    group = ConjunctionPhrase(conjunction, [first, second])
    token, repeat = VectorSpace(), VectorSpace()
    token.phrase = group
    repeat.phrase = first
    hyp = TokenizationHypothesis([token, repeat], 1.0, "coordinated")
    assert hyp.get_phrases(phrase_type) == [first, second, first]
    assert hyp.get_phrases(ConjunctionPhrase) == [group]
    assert group.conjunction == "or"
    assert group.phrases == [first, second]


@pytest.mark.parametrize("scene", [None, TestSceneAdapter()])
def test_direct_extraction_is_independent_of_scene(neutral_latn, scene):
    executor = LATNLayerExecutor(scene)
    result = executor.execute("inspect the box and the chair", tokenize_only=True)
    assert [np.noun for np in result.noun_phrases] == ["box", "chair"]
    assert len(result.sentence_phrases) == 1
    assert result.hypotheses[0].get_phrases(NounPhrase) == []

    result = executor.execute("inspect the box on the table and near the chair", tokenize_only=True)
    assert [pp.preposition for pp in result.prepositional_phrases] == ["on", "near"]
    free, attached = result.hypothesis_history[3]
    assert free.get_phrases(PrepositionalPhrase) == result.prepositional_phrases
    assert attached.get_phrases(PrepositionalPhrase) == []
    assert attached.get_phrases(NounPhrase)[0].prepositions
    assert len(result.verb_phrases) == len(result.sentence_phrases) == 2


def test_extraction_does_not_force_a_deferred_reference(neutral_latn):
    result = LATNLayerExecutor(TestSceneAdapter()).execute_layer2("the box")
    np, = result.noun_phrases
    assert isinstance(np.grounding, GroundingPromise)
    assert result.hypotheses[0].get_phrases(NounPhrase)[0] is np
    assert not np.grounding.resolved
