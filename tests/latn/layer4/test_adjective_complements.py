from latn.lexer.latn_layer_executor import LATNLayerExecutor
from latn.lexer.vector_space import vector_from_features
from latn.pos.verb_phrase import VerbPhrase


def test_result_adjective_retains_source_text_and_host_vector(neutral_latn):
    result = LATNLayerExecutor().execute_layer4("modify it green", tokenize_only=True)
    vp, = result.verb_phrases
    assert vp.noun_phrase.pronoun == "it"
    assert vp.noun_phrase.vector["test_quality"] == 0.0
    assert vp.adjective_complements == ["green"]
    complement, = vp.complement_phrases
    assert complement.vector["test_quality"] == 1.0


def test_unwrapped_adjective_keeps_lexical_vector(neutral_latn):
    token = vector_from_features("adj", test_quality=0.75)
    token.word = "bright"
    vp = VerbPhrase()
    vp.apply_adjective(token)
    assert vp.adjective_complements == ["bright"]
    assert vp.complement_phrases[0] is token
    assert vp.complement_phrases[0]["test_quality"] == 0.75
