"""A conjunction of literal-vector NPs grounds to an ordered coordinate list.

Exercises the same generic comma/"and" coordination every nonterminal type
gets (LATNLayerTokenizer.find_nonterminal_sequences) applied to bracket
literals specifically — the case a 2D host uses for a multi-point route
("[x1,y1], [x2,y2], [x3,y3]") rather than a single destination.
"""

from latn.lexer.latn_layer_executor import LATNLayerExecutor
from latn.pos.conjunction_phrase import ConjunctionPhrase
from latn.pos.noun_phrase import NounPhrase


def _single_np(sentence: str):
    result = LATNLayerExecutor().execute_layer2(sentence, tokenize_only=True)
    hypothesis, = result.hypotheses
    token, = hypothesis.get_tokens_of_type("NP")
    group = token.phrase
    expected = group.phrases if isinstance(group, ConjunctionPhrase) else [group]
    assert result.noun_phrases == expected
    return group


def test_single_bracket_literal_grounds_to_one_vector():
    np = _single_np("[15,50]")
    assert isinstance(np, NounPhrase)
    assert np.grounding == {"vectors": [(15.0, 50.0, 0.0)]}


def test_comma_separated_bracket_literals_conjoin_in_order():
    np = _single_np("[15,50], [38,53]")
    assert isinstance(np, ConjunctionPhrase)
    assert np.grounding == {
        "vectors": [(15.0, 50.0, 0.0), (38.0, 53.0, 0.0)]
    }


def test_three_bracket_literals_conjoin_in_order():
    np = _single_np("[1,1], [2,2], [3,3]")
    assert isinstance(np, ConjunctionPhrase)
    assert np.grounding == {
        "vectors": [(1.0, 1.0, 0.0), (2.0, 2.0, 0.0), (3.0, 3.0, 0.0)]
    }
