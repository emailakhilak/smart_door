"""Decides when to speak and what to say. No camera or models needed."""
from collections import deque

import config
from utils.action_recognition import (APPROACHING, HAND_RAISED, LEAVING, PHONE,
                                      STANDING, WALKING, WAVING)
from utils.face_recognition import CONFIRMED, POSSIBLE, UNKNOWN

ACTION_SENTENCES = {
    STANDING: "",
    WAVING: "They are waving.",
    PHONE: "They appear to be talking on the phone.",
    HAND_RAISED: "They are raising a hand, possibly to knock or ring the bell.",
    APPROACHING: "They are coming closer.",
    LEAVING: "They appear to be leaving.",
    WALKING: "They are walking past.",
}


def join_words(words):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def with_article(word):
    return f"{'an' if word[0] in 'aeiou' else 'a'} {word}"


def describe_people(identities):
    if not identities:
        return "Someone is at the door, but I cannot see their face clearly."
    sure = sorted({i.name for i in identities if i.status == CONFIRMED})
    maybe = sorted({i.name for i in identities if i.status == POSSIBLE} - set(sure))
    strangers = sum(i.status == UNKNOWN for i in identities)
    parts = list(sure) + [f"possibly {name}" for name in maybe]
    if strangers == 1:
        parts.append("an unknown visitor")
    elif strangers > 1:
        parts.append(f"{strangers} unknown visitors")
    text = join_words(parts)
    verb = "is" if len(parts) == 1 and strangers <= 1 else "are"
    return f"{text[0].upper()}{text[1:]} {verb} at the door."


class Announcer:
    def __init__(self, history=lambda name: ""):
        self.history = history
        self._reset()

    def _reset(self):
        self.started = self.last_present = None
        self.greeted = False
        self.said_names, self.said_strangers, self.said_objects = set(), 0, set()
        self.said_actions = {}
        self.scans = deque(maxlen=3)

    def add_object_scan(self, objects):
        self.scans.append(set(objects))

    def _steady_objects(self):
        """Objects seen in at least two of the last three scans."""
        return {o for scan in self.scans for o in scan
                if sum(o in other for other in self.scans) >= 2}

    def update(self, now, present, identities, action):
        """Return a sentence to speak, or None."""
        if not present:
            if self.last_present is not None and now - self.last_present > config.ABSENCE_RESET_SECONDS:
                self._reset()
            return None
        self.last_present = now
        if self.started is None:
            self.started = now
        if now - self.started < config.SETTLE_SECONDS:
            return None

        names = {i.name for i in identities if i.status != UNKNOWN}
        strangers = sum(i.status == UNKNOWN for i in identities)
        objects = self._steady_objects()
        new_names = names - self.said_names
        new_objects = objects - self.said_objects
        new_action = (action != STANDING
                      and now - self.said_actions.get(action, -1e9) > config.ACTION_REPEAT_SECONDS)
        new_people = not self.greeted or new_names or strangers > self.said_strangers

        sentences = []
        if new_people:
            sentences.append(describe_people(identities))
        if new_objects:
            items = join_words([with_article(o) for o in sorted(new_objects)])
            sentences.append(f"I can see {items} with them.")
        if new_action:
            sentences.append(ACTION_SENTENCES[action])
            self.said_actions[action] = now
        sentences += [self.history(name) for name in sorted(new_names)]

        self.greeted = True
        self.said_names |= names
        self.said_strangers = max(self.said_strangers, strangers)
        self.said_objects |= objects
        return " ".join(s for s in sentences if s) or None
