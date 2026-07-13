#!/usr/bin/env python
from __future__ import annotations

import os
import math
import logging
import pickle
from pathlib import Path
from typing import Dict, Set

import click as ck
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_curve, auc

from tensorflow.keras.layers import (
    Input, Conv1D, MaxPooling1D, Flatten,
    Dense, Dropout, Add, LayerNormalization, Multiply,
)
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Sequence
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, CSVLogger,
)

from utils import Ontology

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
logging.basicConfig(level=logging.INFO)

ESM_VEC_NPY = "data/esm_vecs.npy"
ESM_VEC_IDS = "data/esm_vecs_ids.pkl"

logging.info("Loading ESM embeddings ...")
ESM_VECS: np.ndarray = np.load(ESM_VEC_NPY)
ESM_IDS: list[str] = pickle.load(open(ESM_VEC_IDS, "rb"))
ID2IDX: Dict[str, int] = {pid: i for i, pid in enumerate(ESM_IDS)}
FEAT_DIM = ESM_VECS.shape[1]
logging.info("ESM embeddings shape %s", ESM_VECS.shape)


def focal_loss(alpha: float = 0.12, gamma: float = 1.5):
    import tensorflow.keras.backend as K

    def _loss(y_true, y_pred):
        y_true = K.cast(y_true, tf.float32)
        y_pred = K.clip(y_pred, 1e-7, 1 - 1e-7)
        pt = tf.where(K.equal(y_true, 1), y_pred, 1 - y_pred)
        w = tf.where(K.equal(y_true, 1), alpha, 1 - alpha)
        return K.mean(w * K.pow(1 - pt, gamma) *
                      K.binary_crossentropy(y_true, y_pred), axis=-1)

    return _loss


def create_model(nb_classes: int, lr: float = 1e-4) -> Model:
    inp = Input(shape=(FEAT_DIM, 1), dtype=tf.float32)

    x = Conv1D(256, kernel_size=9, activation="relu", padding="same")(inp)
    x = MaxPooling1D(pool_size=2)(x)
    x = Conv1D(128, kernel_size=5, activation="relu", padding="same")(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Flatten()(x)

    x = Dropout(0.1)(x)
    x = Dense(512, activation="relu")(x)
    x = Dropout(0.5)(x)

    res = Dense(512, activation="relu")(x)
    res = Dropout(0.3)(res)
    res = Dense(512)(res)
    x = Add()([x, res])
    x = LayerNormalization()(x)

    gate = Dense(512, activation="sigmoid")(x)
    x = Dense(512)(x)
    x = Multiply()([x, gate])

    out = Dense(nb_classes, activation="sigmoid")(x)

    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer=Adam(lr), loss=focal_loss())
    logging.info("Model compilation finished")
    return model


class DFGenerator(Sequence):
    def __init__(self, df: pd.DataFrame, terms_dict: Dict[str, int],
                 nb_classes: int, batch_size: int):
        self.df = df.reset_index(drop=True)
        self.terms_dict = terms_dict
        self.nb_classes = nb_classes
        self.batch_size = batch_size

    def __len__(self):
        return math.ceil(len(self.df) / self.batch_size)

    def __getitem__(self, idx):
        batch_df = self.df.iloc[idx * self.batch_size: (idx + 1) * self.batch_size]
        X = np.zeros((len(batch_df), FEAT_DIM, 1), dtype=np.float32)
        Y = np.zeros((len(batch_df), self.nb_classes), dtype=np.int32)
        missing: Set[str] = set()

        for i, row in enumerate(batch_df.itertuples()):
            pid = row.proteins
            if pid in ID2IDX:
                X[i, :, 0] = ESM_VECS[ID2IDX[pid]]
            else:
                missing.add(pid)
            for go_id in row.prop_annotations:
                if go_id in self.terms_dict:
                    Y[i, self.terms_dict[go_id]] = 1

        if missing:
            logging.debug("%d proteins missing embeddings", len(missing))
        return X, Y

    def on_epoch_end(self):
        pass


@ck.command()
@ck.option("--go-file", default="data/go.obo")
@ck.option("--train-data-file", default="data/train_data.pkl")
@ck.option("--test-data-file", default="data/test_data.pkl")
@ck.option("--terms-file", default="data/terms.pkl")
@ck.option("--model-file", default="data/model.h5")
@ck.option("--out-file", default="data/predictions.pkl")
@ck.option("--split", default=0.9, help="train/valid split")
@ck.option("--batch-size", default=128)
@ck.option("--epochs", default=15)
@ck.option("--load", is_flag=True, help="Load pretrained model")
@ck.option("--logger-file", default="data/training.csv")
@ck.option("--device", default="gpu:0")
def main(go_file, train_data_file, test_data_file, terms_file,
         model_file, out_file, split, batch_size, epochs, load,
         logger_file, device):

    go = Ontology(go_file, with_rels=True)
    terms = pd.read_pickle(terms_file)["terms"].values.flatten()
    terms_dict = {v: i for i, v in enumerate(terms)}
    nb_classes = len(terms)

    train_df, valid_df = _train_valid_split(pd.read_pickle(train_data_file), split)
    test_df = pd.read_pickle(test_data_file)

    with tf.device("/" + device):
        test_gen = DFGenerator(test_df, terms_dict, nb_classes, batch_size)

        if load and Path(model_file).exists():
            logging.info("Loading pretrained model ...")
            model = load_model(model_file, custom_objects={"focal_loss": focal_loss()})
        else:
            model = create_model(nb_classes)
            _train(model, train_df, valid_df, terms_dict,
                   nb_classes, batch_size, epochs, model_file, logger_file)

        logging.info("Evaluating ...")
        loss = model.evaluate(test_gen, verbose=0)
        logging.info("Test loss %.4f", loss)

        logging.info("Predicting ...")
        preds = model.predict(test_gen, verbose=0)

    test_df = test_df.copy()
    test_df["preds"] = list(preds)
    test_df.to_pickle(out_file)
    logging.info("Saved predictions -> %s", out_file)

    test_labels = _build_label_matrix(test_df, terms_dict, nb_classes)
    roc_auc = _compute_roc(test_labels, preds)
    logging.info("ROC AUC: %.3f", roc_auc)


def _train(model, train_df, valid_df, terms_dict,
           nb_classes, batch_size, epochs, model_file, logger_file):
    train_gen = DFGenerator(train_df, terms_dict, nb_classes, batch_size)
    valid_gen = DFGenerator(valid_df, terms_dict, nb_classes, batch_size)
    callbacks = [
        CSVLogger(logger_file),
        ModelCheckpoint(model_file, save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=5, verbose=1),
    ]
    model.fit(
        train_gen,
        validation_data=valid_gen,
        epochs=epochs,
        steps_per_epoch=len(train_gen),
        validation_steps=len(valid_gen),
        callbacks=callbacks,
        workers=4,
        max_queue_size=10,
    )
    model.save(model_file)


def _train_valid_split(df: pd.DataFrame, split: float):
    idx = np.arange(len(df))
    np.random.seed(0)
    np.random.shuffle(idx)
    cut = int(len(df) * split)
    return (df.iloc[idx[:cut]].reset_index(drop=True),
            df.iloc[idx[cut:]].reset_index(drop=True))


def _build_label_matrix(df: pd.DataFrame,
                        terms_dict: Dict[str, int],
                        nb_classes: int) -> np.ndarray:
    labels = np.zeros((len(df), nb_classes), dtype=np.int32)
    for i, ann in enumerate(df.prop_annotations):
        for go_id in ann:
            if go_id in terms_dict:
                labels[i, terms_dict[go_id]] = 1
    return labels


def _compute_roc(labels: np.ndarray, preds: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(labels.flatten(), preds.flatten())
    return auc(fpr, tpr)


if __name__ == "__main__":
    tf.config.set_soft_device_placement(True)
    main()
