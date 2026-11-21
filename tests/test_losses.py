import unittest
import tensorflow as tf
from src.losses.iou_loss import bbox_iou_tf, BboxLossTF


class TestBboxLossTF(unittest.TestCase):

    def test_identical_boxes_yield_zero_loss(self):
        # Two identical boxes: [x1, y1, x2, y2]
        box1 = tf.constant([[10.0, 10.0, 50.0, 50.0]], dtype=tf.float32)
        box2 = tf.constant([[10.0, 10.0, 50.0, 50.0]], dtype=tf.float32)

        for iou_type in ["iou", "giou", "diou", "ciou"]:
            loss_fn = BboxLossTF(iou_type=iou_type)
            loss = loss_fn(box1, box2).numpy()
            self.assertAlmostEqual(
                float(loss), 0.0, places=4,
                msg=f"{iou_type} failed on identical boxes: expected 0, got {loss}"
            )

    def test_disjoint_boxes_yield_high_loss(self):
        # Disjoint boxes far apart
        box1 = tf.constant([[0.0, 0.0, 10.0, 10.0]], dtype=tf.float32)
        box2 = tf.constant([[100.0, 100.0, 110.0, 110.0]], dtype=tf.float32)

        for iou_type in ["iou", "giou", "diou", "ciou"]:
            iou_val = bbox_iou_tf(box1, box2, iou_type=iou_type).numpy()[0, 0]
            loss_fn = BboxLossTF(iou_type=iou_type)
            loss = loss_fn(box1, box2).numpy()

            if iou_type == "iou":
                self.assertAlmostEqual(float(iou_val), 0.0, places=4)
                self.assertAlmostEqual(float(loss), 1.0, places=4)
            else:
                self.assertLess(float(iou_val), 0.0)
                self.assertGreater(float(loss), 1.0)

    def test_box_inside_another(self):
        # box2 is strictly inside box1
        box1 = tf.constant([[0.0, 0.0, 100.0, 100.0]], dtype=tf.float32)
        box2 = tf.constant([[25.0, 25.0, 75.0, 75.0]], dtype=tf.float32)

        for iou_type in ["iou", "giou", "diou", "ciou"]:
            iou_val = bbox_iou_tf(box1, box2, iou_type=iou_type).numpy()[0, 0]
            loss_fn = BboxLossTF(iou_type=iou_type)
            loss = loss_fn(box1, box2).numpy()

            # Intersection is 50x50 = 2500, Union is 100x100 = 10000 -> IoU = 0.25
            self.assertGreater(float(iou_val), 0.0)
            self.assertLess(float(iou_val), 1.0)
            self.assertGreater(float(loss), 0.0)
            self.assertLess(float(loss), 1.0)


if __name__ == "__main__":
    unittest.main()
