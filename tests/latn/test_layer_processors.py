"""Processor dispatch and the application-facing parse boundary."""

from latn.lexer.latn_layer_executor import LATNLayerExecutor
from latn.lexer.spatial_policy import use_spatial_policy
from latn.lexer.vp_policy import use_vp_policy
from latn.parser import parse
from tests.latn.support import TestEntity, TestSceneAdapter


def test_host_only_sees_sentence_and_question_results(neutral_latn):
    for scene in (None, TestSceneAdapter([TestEntity("box")])):
        result = parse("inspect the box", scene)
        assert result.success and result.error is None
        assert result.sentence_phrases[0].predicate.verb == "inspect"
        assert not result.question_phrases
        assert not hasattr(result, "history")
        assert not hasattr(result, "layer4_result")
    assert parse("what is it").question_phrases[0].wh_word == "what"
    failure = parse("")
    assert not failure.success and failure.error


def test_shared_processor_contract_and_scene_replacement(neutral_latn, monkeypatch):
    executor = LATNLayerExecutor()
    scene = TestSceneAdapter([TestEntity("box")])
    for adapter, syntax_only in [(scene, False), (scene, True), (None, False)]:
        executor.update_scene_model(adapter)
        visits = []
        for n, processor in executor._processors.items():
            def observe(result, *, ground, number=n, process=processor.process):
                visits.append((number, id(result), ground))
                process(result, ground=ground)

            monkeypatch.setattr(processor, "process", observe)
        result = executor.execute("inspect the box", tokenize_only=syntax_only)
        assert result.success
        enabled = adapter is not None and not syntax_only
        assert visits == [(n, id(result), enabled) for n in range(2, 6)]
        assert bool(result.history[2].grounding_results) == enabled


def test_attachment_expansion_always_runs_but_validation_is_scoped(neutral_latn):
    class Reject:
        def applies_to(self, token):
            return True

        def validate(self, token, left, right):
            return False

    executor = LATNLayerExecutor(TestSceneAdapter([TestEntity("box"), TestEntity("table")]))
    sentence = "inspect the box on the table"
    with use_spatial_policy(Reject()):
        assert len(executor.execute_layer3(sentence, tokenize_only=True).hypotheses) == 2
        assert len(executor.execute_layer3(sentence).hypotheses) == 1
    assert len(executor.execute_layer3(sentence).hypotheses) == 2


def test_vp_policy_is_resolved_at_parse_time(neutral_latn):
    class Reject:
        def validate_vp(self, vp):
            return False

    executor = LATNLayerExecutor(TestSceneAdapter([TestEntity("box")]))
    with use_vp_policy(Reject()):
        assert not executor.execute("inspect the box").history[4].hypotheses
    assert executor.execute("inspect the box").history[4].hypotheses
