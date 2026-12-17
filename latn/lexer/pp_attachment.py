"""Structural PP attachment search with optional incremental validation."""

from copy import deepcopy
from typing import Callable, List, Optional

from latn.lexer.hypothesis import TokenizationHypothesis
from latn.pos.conjunction_phrase import ConjunctionPhrase
from latn.pos.noun_phrase import NounPhrase
from latn.pos.prepositional_phrase import PrepositionalPhrase


def expand_pp_attachments(
    layer3_hypotheses: List[TokenizationHypothesis],
    attachment_validator: Optional[Callable[[NounPhrase], bool]] = None,
    hypothesis_validator: Optional[Callable[[TokenizationHypothesis], bool]] = None,
) -> List[TokenizationHypothesis]:
    """Expand Layer 3 hypotheses, pruning invalid attachments during search.

    Each PP may remain as a token or attach to any preceding NP or PP. An
    attachment to a preceding PP binds to that PP's noun phrase. Attached
    PPs are removed from the token stream because their meaning is carried
    by the target noun phrase. When validators are supplied, depth-first
    search stops an invalid branch before constructing its descendants.
    """
    all_combinations = []

    for hypothesis in layer3_hypotheses:
        pp_positions = []
        attachment_options = []

        for i, token in enumerate(hypothesis.tokens):
            if not token.isa("PP"):
                continue

            pp_positions.append(i)
            targets = [None]
            for j, preceding_token in enumerate(hypothesis.tokens[:i]):
                if preceding_token.isa("NP") or preceding_token.isa("PP"):
                    targets.append(j)
            attachment_options.append(targets)

        if not pp_positions:
            if hypothesis_validator is None or hypothesis_validator(hypothesis):
                all_combinations.append(hypothesis)
            continue

        def search(current_hypothesis, option_index, tokens_to_remove):
            if option_index == len(pp_positions):
                current_hypothesis.tokens = [
                    token
                    for i, token in enumerate(current_hypothesis.tokens)
                    if i not in tokens_to_remove
                ]
                num_tokens = len(current_hypothesis.tokens)
                current_hypothesis.confidence = (
                    hypothesis.confidence / num_tokens
                    if num_tokens > 0
                    else hypothesis.confidence
                )
                if (
                    hypothesis_validator is None
                    or hypothesis_validator(current_hypothesis)
                ):
                    all_combinations.append(current_hypothesis)
                return

            pp_idx = pp_positions[option_index]
            for target_idx in attachment_options[option_index]:
                branch = deepcopy(current_hypothesis)
                branch_removals = set(tokens_to_remove)
                if target_idx is None:
                    search(branch, option_index + 1, branch_removals)
                    continue

                pp_token = branch.tokens[pp_idx]
                target_token = branch.tokens[target_idx]
                if target_token.isa("NP"):
                    targets = [target_token.phrase]
                else:
                    target_phrase = target_token.phrase
                    if isinstance(target_phrase, ConjunctionPhrase):
                        targets = [
                            phrase.noun_phrase
                            for phrase in target_phrase.phrases
                            if isinstance(phrase, PrepositionalPhrase)
                            and phrase.noun_phrase is not None
                        ]
                    else:
                        targets = [target_phrase.noun_phrase]

                attached = False
                valid = True
                for target in targets:
                    if target is None:
                        continue
                    target.add_prepositional_phrase(pp_token.phrase)
                    attached = True
                    if (
                        attachment_validator is not None
                        and not attachment_validator(target)
                    ):
                        valid = False
                        break
                if attached and valid:
                    branch_removals.add(pp_idx)
                    search(branch, option_index + 1, branch_removals)

        search(hypothesis, 0, set())

    return all_combinations
