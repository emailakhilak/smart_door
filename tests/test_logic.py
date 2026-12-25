from datetime import datetime

import numpy as np

from database.db_manager import delete_person, init_db, load_gallery, save_embeddings
from utils.action_recognition import (APPROACHING, HAND_RAISED, LEAVING, PHONE, STANDING,
                                      WALKING, WAVING, ActionRecognizer)
from utils.announcer import Announcer
from utils.face_recognition import (CONFIRMED, POSSIBLE, UNKNOWN, FaceTracker, Identity,
                                    match)
from utils.object_detection import near
from utils.visitor_history import record_and_describe_visit

GALLERY = {"Asha": np.tile([1.0, 0.0], (5, 1))}


def probe(similarity):
    return np.array([similarity, (1 - similarity ** 2) ** 0.5])


def test_match_levels():
    assert match(probe(0.2), GALLERY).status == UNKNOWN
    assert match(probe(0.40), GALLERY).status == POSSIBLE
    assert match(probe(0.80), GALLERY).status == CONFIRMED
    assert match(probe(0.80), {}).status == UNKNOWN


def test_two_similar_people_are_not_confirmed():
    twins = {"A": GALLERY["Asha"], "B": GALLERY["Asha"]}
    assert match(probe(0.9), twins).status == POSSIBLE


def test_tracker_ignores_one_bad_frame():
    tracker, box = FaceTracker(), [100, 100, 80, 80]
    good = Identity(CONFIRMED, "Asha", 0.8)
    for i, seen in enumerate([good, good, good, Identity(UNKNOWN)]):
        result = tracker.update(i * 0.1, [(box, seen)])
    assert result[0].name == "Asha"


def test_unknown_visitor_is_always_announced():
    announcer = Announcer()
    assert announcer.update(0.0, True, [Identity(UNKNOWN)], STANDING) is None
    assert "unknown visitor" in announcer.update(2.0, True, [Identity(UNKNOWN)], STANDING).lower()
    assert announcer.update(3.0, True, [Identity(UNKNOWN)], STANDING) is None


def test_visitor_without_visible_face_is_announced():
    announcer = Announcer()
    announcer.update(0.0, True, [], STANDING)
    assert "cannot see their face" in announcer.update(2.0, True, [], STANDING)


def test_objects_need_two_scans_and_are_said_once():
    announcer = Announcer()
    announcer.add_object_scan(["umbrella"])
    announcer.update(0.0, True, [], STANDING)
    assert "umbrella" not in announcer.update(2.0, True, [], STANDING)
    announcer.add_object_scan(["umbrella"])
    assert "an umbrella" in announcer.update(3.0, True, [], STANDING)
    assert announcer.update(4.0, True, [], STANDING) is None


def test_new_visit_after_absence():
    announcer = Announcer()
    announcer.update(0.0, True, [], STANDING)
    announcer.update(2.0, True, [], STANDING)
    announcer.update(10.0, False, [], STANDING)
    announcer.update(11.0, True, [], STANDING)
    assert announcer.update(13.0, True, [], STANDING) is not None


def test_history_reports_previous_visit():
    init_db()
    assert record_and_describe_visit("Asha", datetime(2026, 1, 1, 9, 30)) == ""
    text = record_and_describe_visit("Asha", datetime(2026, 1, 2, 10, 0))
    assert "2 times" in text and "yesterday at 9:30 AM" in text


def test_save_load_delete():
    init_db()
    save_embeddings("Asha", [probe(1.0)] * 3)
    assert load_gallery()["Asha"].shape == (3, 2)
    assert delete_person("Asha") and not load_gallery()


def test_object_must_be_near_person():
    person = [100, 100, 200, 400]
    assert near([150, 200, 180, 260], person)
    assert not near([500, 200, 560, 260], person)


def body(wrist=(330, 330)):
    points = np.zeros((17, 3))
    for index, xy in {3: (295, 120), 4: (345, 120), 5: (270, 180), 6: (370, 180),
                      7: (250, 250), 8: (390, 250), 9: (250, 330), 10: wrist}.items():
        points[index] = (*xy, 1.0)
    return points


def run_actions(wrist_at=lambda i: (390, 330), box_at=lambda i: [200, 80, 440, 470]):
    recogniser = ActionRecognizer()
    for i in range(30):
        result = recogniser.update(i * 0.1, body(wrist_at(i)), box_at(i), 640)
    return result


def test_actions():
    assert run_actions() == STANDING
    assert run_actions(lambda i: (390 + (40 if (i // 3) % 2 else -40), 130)) == WAVING
    assert run_actions(lambda i: (355, 130)) == PHONE
    assert run_actions(lambda i: (400, 190)) == HAND_RAISED
    assert run_actions(box_at=lambda i: [200 - i * 3, 80, 440 + i * 3, 470]) == APPROACHING
    assert run_actions(box_at=lambda i: [200 + i * 3, 80, 440 - i * 3, 470]) == LEAVING
    assert run_actions(box_at=lambda i: [i * 12, 80, 240 + i * 12, 470]) == WALKING
