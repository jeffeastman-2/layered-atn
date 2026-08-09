

from typing import List

class ConjunctionPhrase:
    def __init__(self, tok, phrases=None):
        self.conjunction = tok.word
        self.vector = tok
        self.phrases: List = phrases if phrases is not None else []  # NPs or PPs or VPs or SPs

    def __repr__(self):
        return f"ConjunctionPhrase({self.conjunction} {self.phrases})"

    def get_last(self):
        return self.phrases[-1] if self.phrases else None

    def printString(self):
        """Print the string representation of the conjunction phrase."""
        parts = [f"{item.printString()}" for item in self.phrases]
        str =  "{" + f" *{self.conjunction}* ".join(parts) + "}"
        if self.phrases and hasattr(self.phrases[0], 'prepositions') and self.phrases[0].prepositions:
            str = '(' + str # Add prepositions of the first (noun) phrase because they apply to the whole conjunction
            str += " " + " ".join(prep.printString() for prep in self.phrases[0].prepositions) + ")"
        return str
    
    def equals(self, other):
        """Deep equality comparison using phrases to compare tree structures."""
        if not isinstance(other, ConjunctionPhrase):
            return False
        self_phrases = self.phrases
        other_phrases = other.phrases
        # Compare the phrases lists
        if len(self_phrases) != len(other_phrases):
            return False
        for i in range(len(self_phrases)):
            if not self_phrases[i].equals(other_phrases[i]):  # Complete the comparison
                return False            
        return True

    def evaluate_boolean_function(self, func):
        if self.vector.isa("conj"):
            for phrase in self.phrases:
                    if not func(phrase):
                        return False
            return True
        elif self.vector.isa("disj"):
            for phrase in self.phrases:
                if func(phrase):
                    return True
            return False
        else:
            raise ValueError(f"Unknown conjunction type: {self.vector}")

    @property
    def grounding(self):
        """Return the grounding information for the conjunction phrase.

        A caller reading .grounding never needs to know whether it has one
        phrase or many: 'scene_objects' merges into a set (unordered, as
        object identity is what matters for "take the torch and the shield"),
        while 'vectors' concatenates in phrase order (order matters for a
        literal-coordinate route — "[x1,y1], [x2,y2]" is a path, not a set).
        """
        all_grounded = True
        all_objects = set()
        all_vectors = []
        for phrase in self.phrases:
            g = phrase.grounding if hasattr(phrase, 'grounding') else None
            if g:
                if 'scene_objects' in g:
                    all_objects.update(g['scene_objects'])
                if 'vectors' in g:
                    all_vectors.extend(g['vectors'])
            else:
                all_grounded = False
        if not all_grounded:
            return None
        result = {}
        if all_objects:
            result['scene_objects'] = all_objects
        if all_vectors:
            result['vectors'] = all_vectors
        return result or None
        
    def add_prepositional_phrase(self, phrase):
        for np in self.phrases:
            if hasattr(np, 'add_prepositional_phrase'):
                np.add_prepositional_phrase(phrase)

    @property
    def prepositions(self):
        if self.phrases and hasattr(self.phrases[0], 'prepositions'):
            return self.phrases[0].prepositions
        else:
            return []