# LSTM.py
# -*- coding: utf-8 -*-
"""
Triển khai mô hình ngôn ngữ LSTM cho tiếng Việt.
"""

import numpy as np
from collections import Counter
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

class LSTMLM:
    def __init__(self, seq_len=20, embedding_dim=128, lstm_units=256):
        self.seq_len = seq_len
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.token2idx = {}
        self.idx2token = {}
        self.model = None

    def build_vocab(self, tokens, min_freq=1):
        counter = Counter(tokens)
        vocab = [tok for tok, c in counter.items() if c >= min_freq]
        vocab = sorted(vocab)
        self.token2idx = {tok: idx+1 for idx, tok in enumerate(vocab)}  # 0 for padding
        for sp in ['<unk>', '<s>', '</s>']:
            if sp not in self.token2idx:
                self.token2idx[sp] = len(self.token2idx) + 1
        self.idx2token = {i: t for t, i in self.token2idx.items()}

    def texts_to_sequences(self, tokens):
        unk = self.token2idx.get('<unk>')
        return [self.token2idx.get(t, unk) for t in tokens]

    def make_dataset(self, tokens):
        seq = self.texts_to_sequences(tokens)
        X, y = [], []
        for i in range(self.seq_len, len(seq)):
            X.append(seq[i-self.seq_len:i])
            y.append(seq[i])
        return (tf.constant(X, dtype=tf.int32), tf.constant(y, dtype=tf.int32))

    def build_model(self):
        vocab_size = max(self.token2idx.values()) + 1
        model = Sequential([
            Embedding(vocab_size, self.embedding_dim, input_length=self.seq_len),
            LSTM(self.lstm_units, return_sequences=False),
            Dense(vocab_size, activation='softmax')
        ])
        model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        self.model = model
        return model

    def train(self, tokens, epochs=10, batch_size=128, min_freq=1):
        self.build_vocab(tokens, min_freq=min_freq)
        X, y = self.make_dataset(tokens)
        if len(X) == 0:
            raise RuntimeError("Dữ liệu quá ngắn so với seq_len.")
        model = self.build_model()
        model.fit(X, y, epochs=epochs, batch_size=batch_size)
        self.model = model

    def sample_from_probs(self, probs, temperature=1.0):
        if temperature <= 0:
            return int(probs.argmax())
        p = np.asarray(probs).astype('float64')
        p = np.log(p + 1e-9) / temperature
        exp_p = np.exp(p)
        p = exp_p / np.sum(exp_p)
        return np.random.choice(len(p), p=p)

    def generate(self, prompt_tokens, length=40, temperature=1.0):
        if self.model is None:
            raise RuntimeError("Model chưa được huấn luyện.")
        seq = self.texts_to_sequences(prompt_tokens)
        seq = [0]*(max(0, self.seq_len - len(seq))) + seq[-self.seq_len:]
        out = list(prompt_tokens)
        for _ in range(length):
            inp = np.array([seq[-self.seq_len:]])
            probs = self.model.predict(inp, verbose=0)[0]
            idx = self.sample_from_probs(probs, temperature=temperature)
            token = self.idx2token.get(idx, '<unk>')
            if token == '</s>':
                break
            out.append(token)
            seq.append(idx)
        return out
