import math
import tensorflow as tf


def bbox_iou_tf(box1: tf.Tensor, box2: tf.Tensor, iou_type: str = "ciou", eps: float = 1e-7) -> tf.Tensor:
    """
    Compute IoU, GIoU, DIoU, or CIoU between two sets of bounding boxes using TensorFlow.
    Boxes are expected in xyxy format: (x1, y1, x2, y2).
    """
    iou_type = iou_type.lower()
    valid_types = {"iou", "giou", "diou", "ciou"}
    if iou_type not in valid_types:
        raise ValueError(f"Unsupported iou_type: {iou_type}. Supported: {valid_types}")

    box1 = tf.cast(box1, tf.float32)
    box2 = tf.cast(box2, tf.float32)

    b1_x1, b1_y1, b1_x2, b1_y2 = tf.split(box1, 4, axis=-1)
    b2_x1, b2_y1, b2_x2, b2_y2 = tf.split(box2, 4, axis=-1)

    w1 = tf.maximum(0.0, b1_x2 - b1_x1)
    h1 = tf.maximum(0.0, b1_y2 - b1_y1)
    w2 = tf.maximum(0.0, b2_x2 - b2_x1)
    h2 = tf.maximum(0.0, b2_y2 - b2_y1)

    inter_x1 = tf.maximum(b1_x1, b2_x1)
    inter_y1 = tf.maximum(b1_y1, b2_y1)
    inter_x2 = tf.minimum(b1_x2, b2_x2)
    inter_y2 = tf.minimum(b1_y2, b2_y2)

    inter_w = tf.maximum(0.0, inter_x2 - inter_x1)
    inter_h = tf.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union_area = (w1 * h1) + (w2 * h2) - inter_area + eps
    iou = inter_area / union_area

    if iou_type == "iou":
        return iou

    # Smallest enclosing box
    c_x1 = tf.minimum(b1_x1, b2_x1)
    c_y1 = tf.minimum(b1_y1, b2_y1)
    c_x2 = tf.maximum(b1_x2, b2_x2)
    c_y2 = tf.maximum(b1_y2, b2_y2)

    c_w = tf.maximum(0.0, c_x2 - c_x1)
    c_h = tf.maximum(0.0, c_y2 - c_y1)

    if iou_type == "giou":
        c_area = (c_w * c_h) + eps
        giou = iou - (c_area - union_area) / c_area
        return giou

    # Center distance & enclosing diagonal for DIoU and CIoU
    c2 = tf.square(c_w) + tf.square(c_h) + eps
    b1_cx = (b1_x1 + b1_x2) / 2.0
    b1_cy = (b1_y1 + b1_y2) / 2.0
    b2_cx = (b2_x1 + b2_x2) / 2.0
    b2_cy = (b2_y1 + b2_y2) / 2.0
    rho2 = tf.square(b1_cx - b2_cx) + tf.square(b1_cy - b2_cy)

    if iou_type == "diou":
        diou = iou - (rho2 / c2)
        return diou

    # CIoU
    pi = math.pi
    atan_diff = tf.atan(w2 / tf.maximum(h2, eps)) - tf.atan(w1 / tf.maximum(h1, eps))
    v = (4.0 / (pi ** 2)) * tf.square(atan_diff)
    alpha = v / (1.0 - iou + v + eps)
    # Stop gradient on alpha * v per original CIoU specification
    alpha_v = tf.stop_gradient(alpha) * v
    ciou = iou - (rho2 / c2 + alpha_v)
    return ciou


class BboxLossTF(tf.keras.losses.Loss):
    """
    Keras bounding box loss module supporting iou, giou, diou, and ciou.
    Calculates 1 - metric.
    """
    def __init__(self, iou_type: str = "ciou", name: str = "bbox_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.iou_type = iou_type.lower()

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        iou_val = bbox_iou_tf(y_pred, y_true, iou_type=self.iou_type)
        return tf.reduce_mean(1.0 - iou_val)

    def get_config(self):
        config = super().get_config()
        config.update({"iou_type": self.iou_type})
        return config
