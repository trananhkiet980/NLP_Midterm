# NGramModel.py
# -*- coding: utf-8 -*-
"""
Triển khai mô hình N-gram với Laplace smoothing và Interpolated Kneser-Ney smoothing.
"""

import random
from collections import defaultdict

class NGramModel:
    def __init__(self, n):
        self.n = n
        self.counts = [defaultdict(int) for _ in range(n+1)]
        self.context_counts = [defaultdict(int) for _ in range(n+1)]
        self.vocab = set()
        self.total_unigrams = 0

    def train(self, tokens):
        # Chuyển toàn bộ về chữ thường và tách thành các từ
        tokens = tokens.lower().split()

        # Thêm token bắt đầu và kết thúc
        padded = ['<s>']*(self.n-1) + tokens + ['</s>']
        for i in range(len(padded)):
            for k in range(1, self.n+1):
                if i - k + 1 < 0:
                    continue
                ngram = tuple(padded[i-k+1:i+1])
                self.counts[k][ngram] += 1
                if k > 1:
                    context = ngram[:-1]
                    self.context_counts[k][context] += 1
                else:
                    self.total_unigrams += 1
                    self.vocab.add(ngram[0])

    def prob_laplace(self, context, word, k=1.0):
        n = len(context) + 1
        if n > self.n:
            context = context[-(self.n-1):]
            n = self.n
        ngram = tuple(list(context) + [word])
        count_ng = self.counts[n].get(ngram, 0)
        count_ctx = 0
        if n > 1:
            count_ctx = self.context_counts[n].get(tuple(context), 0)
        else:
            count_ctx = self.total_unigrams
        V = len(self.vocab) + 2
        return (count_ng + k) / (count_ctx + k * V)

    def prob_kneser_ney(self, context, word, discount=0.75):
        def rec_prob(k, ctx_tuple, w):
            if k == 1:
                cont = 0
                total_cont = 0
                for bigram, cnt in self.counts[2].items():
                    total_cont += 1
                    if bigram[1] == w:
                        cont += 1
                if total_cont == 0:
                    return (self.counts[1].get((w,), 0) + 1e-9) / (self.total_unigrams + 1e-9)
                return cont / total_cont
            ngram = tuple(list(ctx_tuple) + [w])
            c_ng = self.counts[k].get(ngram, 0)
            c_ctx = self.context_counts[k].get(ctx_tuple, 0)
            if c_ctx == 0:
                return rec_prob(k-1, ctx_tuple[1:] if len(ctx_tuple)>0 else (), w)
            unique_cont = sum(1 for ng in self.counts[k] if ng[:-1] == ctx_tuple)
            prob_child = rec_prob(k-1, ctx_tuple[1:] if len(ctx_tuple)>0 else (), w)
            p = max(c_ng - discount, 0) / c_ctx + (discount * unique_cont / c_ctx) * prob_child
            return p

        k = min(self.n, len(context)+1)
        ctx = tuple(context[-(k-1):]) if k>1 else tuple()
        return rec_prob(k, ctx, word)

    def generate_with_ngram(self, prompt_tokens, length=30, method='laplace', **kwargs):
        out = list(prompt_tokens)
        for i in range(length):
            ctx = tuple(out[-(self.n-1):]) if self.n>1 else tuple()
            candidates = list(self.vocab) + ['</s>']
            probs = []
            for w in candidates:
                if method == 'laplace':
                    prob = self.prob_laplace(ctx, w, k=kwargs.get('k', 1.0))
                else:
                    prob = self.prob_kneser_ney(ctx, w, discount=kwargs.get('discount', 0.75))
                probs.append(prob)
            s = sum(probs)
            if s == 0:
                next_w = random.choice(candidates)
            else:
                probs = [p/s for p in probs]
                next_w = random.choices(candidates, weights=probs, k=1)[0]
            if next_w == '</s>':
                break
            out.append(next_w)
        return out
