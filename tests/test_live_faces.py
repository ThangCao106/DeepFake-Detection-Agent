"""Regression coverage for the webcam-in-game and multi-presenter video paths."""
import unittest
from unittest.mock import Mock

import numpy as np

from forensics_kernel import live_faces as live


def frame_series(n, shape=(200, 320), step=0.5):
    generator = np.random.default_rng(25)
    for i in range(n):
        yield i*step, generator.integers(0, 256, (*shape, 3), dtype=np.uint8)


class LiveFaceTests(unittest.TestCase):
    def test_small_persistent_webcam_ignores_transient_larger_game_box(self):
        webcam = (225, 124, 55, 69)
        boxes = iter([[(14, 7, 85, 82), webcam]] + [[webcam]]*7)

        def score(crops):
            self.assertEqual(len(crops), 16)
            self.assertTrue(all(55 <= c.width <= 111 for c in crops))
            return [0.08]*len(crops)

        result = live.assess_faces(frame_series(8), lambda _: next(boxes), score)
        self.assertEqual(result["label"], "NO_SUSTAINED_SIGNAL")
        track, = result["live_face_assessment"]["tracks"]
        self.assertEqual(track["first_box_xywh"], list(webcam))
        self.assertEqual(len(track["samples"]), 8)
        self.assertNotIn("confidence", result)

    def test_small_face_requires_agreement_across_crops_and_time(self):
        box = (42, 30, 51, 66)
        for scores, wanted in [
            ([0.96, 0.10]*6, "INSUFFICIENT_EVIDENCE"),
            ([0.9, 0.91]*2 + [0.08, 0.12]*4, "INSUFFICIENT_EVIDENCE"),
            ([0.96, 0.90]*3 + [0.12, 0.05]*3, "REVIEW_FACE_REGION"),
        ]:
            with self.subTest(scores=scores):
                result = live.assess_faces(frame_series(6), lambda _: [box], lambda _: scores)
                self.assertEqual(result["label"], wanted)

    def test_picture_in_picture_at_1080p_uses_two_crops_above_size_cutoff(self):
        box = (1700, 900, 92, 115)
        result = live.assess_faces(frame_series(4, shape=(1080, 1920)), lambda _: [box],
                                   lambda crops: [0.99, 0.01] * (len(crops)//2))
        self.assertEqual(result["label"], "INSUFFICIENT_EVIDENCE")
        self.assertIn("4/4", live.describe(result, "vi"))

    def test_people_are_scored_separately_even_when_detections_swap_order(self):
        a, b = (20, 35, 83, 93), (182, 30, 90, 105)
        boxes = iter([[a, b], [b, a], [a, b], [b, a]])
        classifier = Mock(side_effect=[[0.09]*4, [0.93]*4])
        result = live.assess_faces(frame_series(4), lambda _: next(boxes), classifier)
        self.assertEqual(result["label"], "REVIEW_FACE_REGION")
        self.assertEqual([t["status"] for t in result["live_face_assessment"]["tracks"]],
                         ["NO_SUSTAINED_SIGNAL", "REVIEW_FACE_REGION"])

    def test_no_face_freeze_and_short_span_abstain_without_calling_classifier(self):
        box = (50, 45, 80, 90)
        _, frozen = next(frame_series(1))
        for samples, boxes in [
            (frame_series(6), []),
            ([(i*0.5, frozen) for i in range(5)], [box]),
            (frame_series(5, step=0.033), [box]),
            ([(0, frozen), (0.5, frozen), (12, frozen), (13, frozen)], [box]),
        ]:
            scorer = Mock(side_effect=AssertionError("unexpected model call"))
            result = live.assess_faces(samples, lambda _: boxes, scorer)
            self.assertEqual(result["label"], "INSUFFICIENT_EVIDENCE")
            scorer.assert_not_called()

    def test_read_native_size_and_clip_boxes(self):
        detector = Mock()
        detector.detect.return_value = (None, np.array([
            [-5, 2, 40, 79, .95], [250, 30, 58, 62, .90]]))
        boxes = live.face_boxes(detector, next(frame_series(1))[1])
        self.assertEqual(boxes, [(250, 30, 58, 62)])
        detector.setInputSize.assert_called_once_with((320, 200))

    def test_routing_for_new_and_existing_files(self):
        self.assertTrue(live.is_live_video("social_live_001.mp4", "auto"))
        self.assertTrue(live.is_live_video("previously_downloaded.mp4", "call"))
        self.assertFalse(live.is_live_video("previously_downloaded.mp4", "auto"))
        self.assertFalse(live.is_live_video("social_live_001.mp3", "auto"))
        self.assertFalse(live.is_live_video("social_live_001.mp4", "general"))

    def test_failed_decode_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "decoded"):
            live.assess_faces([], Mock(), Mock())


if __name__ == "__main__":
    unittest.main()
