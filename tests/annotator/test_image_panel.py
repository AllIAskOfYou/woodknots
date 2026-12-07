"""Image panel: slot stability and view scoring."""

import numpy as np

from mltools.annotator.camera import RenderCam
from mltools.annotator.image_panel import ImagePanel, PanelView, score_views, update_slots


def test_initial_fill_in_rank_order():
    assert update_slots([None, None, None], [7, 3, 9, 1]) == [7, 3, 9]


def test_images_keep_their_slot_when_rank_changes():
    assert update_slots([7, 3, 9], [9, 7, 3, 1]) == [7, 3, 9]


def test_dropped_image_replaced_in_place_by_best_new():
    # 3 drops out of the top 3; 1 is the best-ranked image not shown -> goes into 3's slot
    assert update_slots([7, 3, 9], [9, 1, 7, 3]) == [7, 1, 9]


def test_multiple_replacements_fill_slots_in_order():
    assert update_slots([7, 3, 9], [5, 9, 4, 7]) == [5, 4, 9]


def test_fewer_candidates_leave_empty_slots():
    assert update_slots([7, 3, 9], [3]) == [None, 3, None]
    assert update_slots([None, None, None], []) == [None, None, None]


def test_no_duplicates_ever():
    rng = np.random.default_rng(0)
    slots = [None, None, None]
    for _ in range(500):
        ranked = list(rng.permutation(8)[: rng.integers(0, 8)])
        new = update_slots(slots, ranked)
        shown = [s for s in new if s is not None]
        assert len(shown) == len(set(shown))
        assert set(shown) == set(ranked[:3])
        for old, n in zip(slots, new):  # stability
            if old is not None and old in ranked[:3]:
                assert n == old
        slots = new


def _cam_looking_at(C, target, f=500.0, w=640, h=480):
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]) if abs(z[2]) < 0.9 else np.cross(z, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return RenderCam(f, f, w / 2, h / 2, w, h, R, -R @ C)


def test_scoring_prefers_similar_direction_and_distance():
    target = np.zeros(3)
    view_C = np.array([2.0, 0, 0])
    cams = [
        _cam_looking_at(np.array([2.0, 0.1, 0]), target),  # same direction & distance: best
        _cam_looking_at(np.array([0, 2.0, 0]), target),  # 90 degrees off
        _cam_looking_at(np.array([8.0, 0.4, 0]), target),  # same direction, 4x distance
        _cam_looking_at(np.array([-2.0, 0, 0]), target),  # opposite side
    ]
    # camera that does not see the target (looks away)
    away = _cam_looking_at(np.array([2.0, 0, 0]), np.array([4.0, 0, 0]))
    ranked = score_views(target, view_C, cams + [away])
    order = [i for _, i in ranked]
    assert order[0] == 0
    assert 4 not in order
    assert order.index(1) < order.index(3)
    assert order.index(2) > 0


def test_panel_select_is_stable():
    target = np.zeros(3)
    views = [PanelView(f"{i}", None, _cam_looking_at(np.array([2 * np.cos(a), 2 * np.sin(a), 0.1]), target)) for i, a in enumerate(np.linspace(0, 2 * np.pi, 12, endpoint=False))]
    p = ImagePanel()
    p.set_views(views)
    p.select(target, np.array([2.0, 0.05, 0]))
    first = [s.view for s in p.slots]
    assert set(first) == {0, 1, 11}
    # rotate the view a little: 0 and 1 stay where they are
    p.select(target, 2 * np.array([np.cos(0.4), np.sin(0.4), 0]))
    second = [s.view for s in p.slots]
    assert second[first.index(0)] == 0 and second[first.index(1)] == 1
