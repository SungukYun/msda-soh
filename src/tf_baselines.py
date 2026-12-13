"""TensorFlow implementations of the matched adaptation baselines."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from data import BATCH_SIZE

LR = 1e-4
MMD_LAMBDA = ADV_LAMBDA = 0.05
MULTIMMD_WEIGHT = MDAN_WEIGHT = 0.05


def make_train_dataset(data):
    s1 = tf.data.Dataset.from_tensor_slices((data["s1_x"], data["s1_y"])) \
        .shuffle(1000).batch(BATCH_SIZE, drop_remainder=True)
    s2 = tf.data.Dataset.from_tensor_slices((data["s2_x"], data["s2_y"])) \
        .shuffle(1000).batch(BATCH_SIZE, drop_remainder=True)
    t = tf.data.Dataset.from_tensor_slices(data["t_x"]) \
        .shuffle(1000).batch(BATCH_SIZE, drop_remainder=True)
    return tf.data.Dataset.zip((s1, s2, t))


def three_class_adv_loss(disc, f1, f2, ft):
    """Three-class cross-entropy for the two sources and target."""
    p1, p2, pt = disc(f1), disc(f2), disc(ft)
    labels = tf.concat([
        tf.zeros((tf.shape(p1)[0],), dtype=tf.int32),
        tf.ones((tf.shape(p2)[0],), dtype=tf.int32),
        2 * tf.ones((tf.shape(pt)[0],), dtype=tf.int32),
    ], axis=0)
    return tf.keras.losses.SparseCategoricalCrossentropy()(labels, tf.concat([p1, p2, pt], axis=0))


class CBiGRUFeatureExtractor(layers.Layer):
    def __init__(self):
        super().__init__()
        self.conv1 = layers.Conv1D(64, 5, strides=2, activation='relu')
        self.pool1 = layers.MaxPool1D(2)
        self.conv2 = layers.Conv1D(64, 5, strides=2, activation='relu')
        self.pool2 = layers.MaxPool1D(2)
        self.flatten = layers.Flatten()
        self.bigru = layers.Bidirectional(layers.GRU(128, return_sequences=False))

    def call(self, x):
        c = self.flatten(self.pool2(self.conv2(self.pool1(self.conv1(x)))))
        g = self.bigru(x)
        return tf.concat([c, g], axis=-1)


def linear_mmd(x, y):
    xx = tf.matmul(x, x, transpose_b=True)
    yy = tf.matmul(y, y, transpose_b=True)
    xy = tf.matmul(x, y, transpose_b=True)
    return tf.reduce_mean(xx) + tf.reduce_mean(yy) - 2.0 * tf.reduce_mean(xy)


def run_msdan(data, epochs):
    extractor = CBiGRUFeatureExtractor()
    generators = [models.Sequential([layers.Dense(128, activation='relu'),
                                     layers.Dense(128, activation='relu')]) for _ in range(2)]
    estimators = [models.Sequential([layers.Dense(64, activation='relu'),
                                     layers.Dense(64, activation='relu'),
                                     layers.Dense(1)]) for _ in range(2)]
    disc = models.Sequential([layers.Dense(64, activation='relu'),
                              layers.Dense(64, activation='relu'),
                              layers.Dense(3, activation='softmax')])
    opt, disc_opt = tf.keras.optimizers.Adam(LR), tf.keras.optimizers.Adam(LR)
    mse = tf.keras.losses.MeanSquaredError()

    @tf.function
    def train_step(s1_x, s1_y, s2_x, s2_y, t_x):
        with tf.GradientTape() as tape:
            cf = [extractor(s1_x, training=True), extractor(s2_x, training=True)]
            cf_t = extractor(t_x, training=True)
            preds = [e(g(c, training=True), training=True)
                     for c, g, e in zip(cf, generators, estimators)]
            adv_loss = three_class_adv_loss(lambda f: disc(f, training=True), cf[0], cf[1], cf_t)
            reg_loss = 0.5 * (mse(s1_y, preds[0]) + mse(s2_y, preds[1]))
            mmd_val = tf.add_n([linear_mmd(c, cf_t) for c in cf])
            total_loss = reg_loss + MMD_LAMBDA * mmd_val + ADV_LAMBDA * adv_loss
        with tf.GradientTape() as tape_d:
            adv_loss_d = three_class_adv_loss(lambda f: disc(f, training=True),
                                              *[tf.stop_gradient(c) for c in (cf[0], cf[1], cf_t)])
        train_vars = (extractor.trainable_variables
                      + [v for g in generators for v in g.trainable_variables]
                      + [v for e in estimators for v in e.trainable_variables])
        opt.apply_gradients(zip(tape.gradient(total_loss, train_vars), train_vars))
        disc_opt.apply_gradients(zip(tape_d.gradient(adv_loss_d, disc.trainable_variables),
                                     disc.trainable_variables))
        return reg_loss, mmd_val, adv_loss, total_loss

    history = train_loop(train_step, make_train_dataset(data), epochs)

    cf_test = extractor(data["test_x"], training=False)
    p1, p2 = (e(g(cf_test, training=False), training=False).numpy().ravel()
              for g, e in zip(generators, estimators))
    return {"pred": 0.5 * p1 + 0.5 * p2, "pred_head1": p1, "pred_head2": p2, "history": history}


def rbf_mmd(x, y, sigmas=(2.0, 4.0, 8.0, 16.0)):
    def kernel(a, b, s):
        a2 = tf.reduce_sum(tf.square(a), axis=1, keepdims=True)
        b2 = tf.reduce_sum(tf.square(b), axis=1, keepdims=True)
        return tf.exp(-(a2 - 2.0 * tf.matmul(a, b, transpose_b=True) + tf.transpose(b2)) / (2.0 * s ** 2))
    return tf.add_n([tf.reduce_mean(kernel(x, x, s)) + tf.reduce_mean(kernel(y, y, s))
                     - 2.0 * tf.reduce_mean(kernel(x, y, s)) for s in sigmas]) / len(sigmas)


def make_grl(lam):
    @tf.custom_gradient
    def grl(x):
        def grad(dy):
            return -lam * dy
        return tf.identity(x), grad
    return grl


def run_mdan_or_mmd(data, epochs, kind):
    extractor = CBiGRUFeatureExtractor()
    predictor = models.Sequential([layers.Dense(128, activation='relu'), layers.BatchNormalization(),
                                   layers.Dropout(0.3), layers.Dense(1)])
    discs = ([models.Sequential([layers.Dense(128, activation='relu'), layers.Dense(64, activation='relu'),
                                 layers.Dense(2, activation='softmax')]) for _ in range(2)] if kind == "mdan" else [])
    opt = tf.keras.optimizers.Adam(LR)
    grl = make_grl(MDAN_WEIGHT)
    mse, cce = tf.keras.losses.MeanSquaredError(), tf.keras.losses.SparseCategoricalCrossentropy()

    @tf.function
    def train_step(s1_x, s1_y, s2_x, s2_y, t_x):
        with tf.GradientTape() as tape:
            f1, f2, ft = extractor(s1_x), extractor(s2_x), extractor(t_x)
            reg_loss = mse(s1_y, predictor(f1, training=True)) + mse(s2_y, predictor(f2, training=True))
            if kind == "mdan":
                mmd_val = tf.constant(0.0)
                adv_loss = 0.0
                for d, fs in zip(discs, (f1, f2)):
                    ps, pt = d(grl(fs)), d(grl(ft))
                    adv_loss += (cce(tf.zeros((tf.shape(ps)[0],), tf.int32), ps)
                                 + cce(tf.ones((tf.shape(pt)[0],), tf.int32), pt))
                total_loss = reg_loss + adv_loss
            else:
                mmd_val = rbf_mmd(f1, ft) + rbf_mmd(f2, ft)
                adv_loss = tf.constant(0.0)
                total_loss = reg_loss + MULTIMMD_WEIGHT * mmd_val
        train_vars = (extractor.trainable_variables + predictor.trainable_variables
                      + [v for d in discs for v in d.trainable_variables])
        grads = tape.gradient(total_loss, train_vars)
        opt.apply_gradients([(g, v) for g, v in zip(grads, train_vars) if g is not None])
        return reg_loss, mmd_val, adv_loss, total_loss

    history = train_loop(train_step, make_train_dataset(data), epochs)
    pred = predictor(extractor(data["test_x"]), training=False).numpy().ravel()
    return {"pred": pred, "pred_head1": pred, "pred_head2": pred, "history": history}


def train_loop(train_step, dataset, epochs):
    history = np.zeros((epochs, 4), dtype=np.float32)
    for epoch in range(epochs):
        sums, n = np.zeros(4), 0
        for (s1_x, s1_y), (s2_x, s2_y), t_x in dataset:
            sums += [v.numpy() for v in train_step(s1_x, s1_y, s2_x, s2_y, t_x)]
            n += 1
        history[epoch] = sums / n
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"    epoch {epoch + 1}/{epochs}  reg={history[epoch, 0]:.4f} "
                  f"align={history[epoch, 1]:.4f} dom={history[epoch, 2]:.4f}", flush=True)
    return history


def fit(method, fold, seed, epochs):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    if method == "msdan":
        result = run_msdan(fold, epochs)
    else:
        result = run_mdan_or_mmd(fold, epochs, method)
    return result["pred"], result["history"]
