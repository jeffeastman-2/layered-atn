"""Shared execution state and compatibility with nested host results."""

import pytest

from latn.lexer import latn_layer_executor as layers
from tests.latn.support import TestEntity, TestSceneAdapter


def test_flat_result_retains_each_stage_and_its_alternatives(neutral_latn):
    scene = TestSceneAdapter([TestEntity("box"), TestEntity("table")])
    executor = layers.LATNLayerExecutor(scene)
    result = executor.execute("inspect the box on the table")

    assert isinstance(result, layers.LayerResult)
    assert result.success and result.layer == 5
    assert [len(h) for h in result.hypothesis_history.values()] == [1, 1, 2, 2, 2]
    assert result.noun_phrases is result.history[2].noun_phrases
    assert result.prepositional_phrases is result.history[3].prepositional_phrases
    assert result.verb_phrases is result.history[4].verb_phrases
    assert result.sentence_phrases is result.history[5].sentence_phrases
    assert result.history[2].grounding_results
    assert result.history[5].layer4_result is result.history[4]
    result.hypotheses.clear()
    assert len(result.hypothesis_history[5]) == 2

    partial = executor.execute("the box", target_layer=2)
    assert list(partial.history) == [1, 2]
    assert not partial.verb_phrases and not partial.sentence_phrases


def test_legacy_host_entry_points_and_nested_types(neutral_latn):
    executor = layers.LATNLayerExecutor()
    record = executor.execute_layer5("inspect the box", True, False)
    for n in range(5, 0, -1):
        assert type(record) is getattr(layers, f"Layer{n}Result")
        assert record.success
        if n > 1:
            record = getattr(record, f"layer{n-1}_result")


def test_analysis_only_tokenizes_once(neutral_latn, monkeypatch):
    calls = []
    tokenize = layers.latn_tokenize_layer1

    def count(sentence):
        calls.append(sentence)
        return tokenize(sentence)

    monkeypatch.setattr(layers, "latn_tokenize_layer1", count)
    analysis = layers.LATNLayerExecutor().get_layer_analysis("the box")
    assert calls == ["the box"]
    assert analysis["layer2"]["noun_phrase_count"] == 1
    assert analysis["layer3"]["success"]


def test_failed_stage_preserves_prior_history_and_stops_work(neutral_latn, monkeypatch):
    executor = layers.LATNLayerExecutor()
    visits = []
    execute = executor._execute_layer

    def fail_pp(spec, result, tokenize_only, report):
        visits.append((spec.number, id(result)))
        if spec.number == 3:
            raise ValueError("bad attachment")
        execute(spec, result, tokenize_only, report)

    monkeypatch.setattr(executor, "_execute_layer", fail_pp)
    result = executor.execute("inspect the box")
    assert visits == [(2, id(result)), (3, id(result))]
    assert not result.success and not result.hypotheses
    assert result.noun_phrases and result.history[2].success
    assert result.history[3].description == "Layer 3 failed: bad attachment"
    assert "bad attachment" in result.history[5].description


@pytest.mark.parametrize("target", [0, 6])
def test_invalid_target(target):
    with pytest.raises(ValueError, match="target_layer"):
        layers.LATNLayerExecutor().execute("the box", target)
