"""TensorFlow / Keras CNN architectures for segmentation and classification."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models


def conv_block(x: tf.Tensor, filters: int, dropout_rate: float = 0.0) -> tf.Tensor:
    """Two 3x3 Conv2D + GroupNorm + ReLU layers (batch-size independent)."""
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.GroupNormalization(groups=8)(x)
    x = layers.Activation("relu")(x)
    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate)(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.GroupNormalization(groups=8)(x)
    x = layers.Activation("relu")(x)
    return x


def build_unet_segmentation_model(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 3,
    base_filters: int = 24,
) -> tf.keras.Model:
    """Build a MobileNetV2-encoder U-Net CNN with GroupNorm decoder for 3-class segmentation."""
    inputs = layers.Input(shape=input_shape, name="image_input")

    # Full-resolution shallow stem preserves tiny spots (e.g., Brown Spot / Leaf Smut)
    s0 = conv_block(inputs, base_filters)

    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    skip_names = [
        "block_1_expand_relu",   # 112x112
        "block_3_expand_relu",   # 56x56
        "block_6_expand_relu",   # 28x28
        "block_13_expand_relu",  # 14x14
        "out_relu",              # 7x7
    ]
    encoder = models.Model(
        inputs=base.input,
        outputs=[base.get_layer(name).output for name in skip_names],
        name="mobilenetv2_encoder",
    )
    # Keep ImageNet BatchNorm statistics fixed so small batches never cause train/val mismatch
    for layer in encoder.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    enc_in = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
    s1, s2, s3, s4, bn = encoder(enc_in)

    u4 = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(bn)
    u4 = layers.Concatenate()([u4, s4])
    d4 = conv_block(u4, 256, dropout_rate=0.15)

    u3 = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(d4)
    u3 = layers.Concatenate()([u3, s3])
    d3 = conv_block(u3, 128, dropout_rate=0.1)

    u2 = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(d3)
    u2 = layers.Concatenate()([u2, s2])
    d2 = conv_block(u2, 64)

    u1 = layers.Conv2DTranspose(32, 2, strides=2, padding="same")(d2)
    u1 = layers.Concatenate()([u1, s1])
    d1 = conv_block(u1, 32)

    u0 = layers.Conv2DTranspose(base_filters, 2, strides=2, padding="same")(d1)
    u0 = layers.Concatenate()([u0, s0])
    d0 = conv_block(u0, base_filters)

    outputs = layers.Conv2D(num_classes, 1, activation="softmax", name="seg_mask")(d0)
    return models.Model(inputs=inputs, outputs=outputs, name="PaddyMobileNetUNet")


@tf.keras.utils.register_keras_serializable(package="PaddySeg")
def weighted_dice_ce_loss(class_weights: tuple[float, ...] = (0.5, 1.0, 3.0)):
    """Combine weighted sparse cross-entropy with macro soft Dice loss."""
    weights_tensor = tf.constant(class_weights, dtype=tf.float32)

    @tf.keras.utils.register_keras_serializable(package="PaddySeg")
    def loss_fn(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true_int = tf.cast(tf.squeeze(y_true, axis=-1), tf.int32)
        num_classes = len(class_weights)
        y_true_oh = tf.one_hot(y_true_int, depth=num_classes)

        y_pred_clipped = tf.clip_by_value(y_pred, 1e-6, 1.0 - 1e-6)
        ce_per_pixel = -tf.reduce_sum(y_true_oh * tf.math.log(y_pred_clipped), axis=-1)
        pixel_weights = tf.gather(weights_tensor, y_true_int)
        weighted_ce = tf.reduce_mean(ce_per_pixel * pixel_weights)

        # Soft Dice across foreground + background classes
        intersection = tf.reduce_sum(y_true_oh * y_pred_clipped, axis=[1, 2])
        union = tf.reduce_sum(y_true_oh + y_pred_clipped, axis=[1, 2])
        dice_per_class = (2.0 * intersection + 1e-5) / (union + 1e-5)
        dice_loss = 1.0 - tf.reduce_mean(dice_per_class)

        return weighted_ce + dice_loss

    return loss_fn


@tf.keras.utils.register_keras_serializable(package="PaddySeg")
class MeanIoUSparse(tf.keras.metrics.Metric):
    """Mean Intersection-over-Union across segmentation classes from sparse integer masks."""

    def __init__(self, num_classes: int = 3, name: str = "mean_iou", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.total_cm = self.add_weight(
            name="total_confusion_matrix",
            shape=(num_classes, num_classes),
            initializer="zeros",
            dtype=tf.float32,
        )

    def update_state(self, y_true: tf.Tensor, y_pred: tf.Tensor, sample_weight=None):
        y_true_flat = tf.reshape(tf.cast(y_true, tf.int32), [-1])
        y_pred_flat = tf.reshape(tf.argmax(y_pred, axis=-1, output_type=tf.int32), [-1])
        cm = tf.math.confusion_matrix(
            y_true_flat, y_pred_flat, num_classes=self.num_classes, dtype=tf.float32
        )
        self.total_cm.assign_add(cm)

    def result(self) -> tf.Tensor:
        diag = tf.linalg.diag_part(self.total_cm)
        row_sum = tf.reduce_sum(self.total_cm, axis=1)
        col_sum = tf.reduce_sum(self.total_cm, axis=0)
        denom = row_sum + col_sum - diag
        valid = tf.greater(denom, 0.0)
        iou = tf.where(valid, diag / tf.maximum(denom, 1e-7), tf.zeros_like(diag))
        return tf.reduce_sum(iou) / tf.maximum(tf.reduce_sum(tf.cast(valid, tf.float32)), 1.0)

    def reset_state(self):
        self.total_cm.assign(tf.zeros_like(self.total_cm))


def build_classifier_model(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 7,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build a MobileNetV2-backed CNN classifier for the 7 paddy leaf classes."""
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape, name="cls_image_input")
    # Input images arrive in [0, 1]; MobileNetV2 expects [-1, 1]
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(192, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="disease_probs")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="PaddyDiseaseCNN")
    return model, base_model
