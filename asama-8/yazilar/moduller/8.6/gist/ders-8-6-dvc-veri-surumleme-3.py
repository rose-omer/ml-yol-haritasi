"""Üç aşamanın ortak yardımcıları (softmax regresyonu, bölme kuralı)."""
import hashlib
import numpy as np
import yaml


def param(bolum):
    with open("params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)[bolum]


def doğrulamada_mi(video_adi, pay):
    """Bölme kuralı: adın md5'i mod 10 < pay ise doğrulama. Video eklenince eski atamalar değişmez."""
    return int(hashlib.md5(video_adi.encode()).hexdigest(), 16) % 10 < pay


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def egit_softmax(X, y, sinif, lr, epoch, l2):
    n, d = X.shape
    W, b = np.zeros((d, sinif)), np.zeros(sinif)
    kayip = []
    for _ in range(epoch):
        P = softmax(X @ W + b)
        kayip.append(-np.log(P[np.arange(n), y]).mean() + 0.5 * l2 * (W * W).sum())
        G = P.copy()
        G[np.arange(n), y] -= 1.0
        G /= n
        W -= lr * (X.T @ G + l2 * W)
        b -= lr * G.sum(axis=0)
    return W, b, kayip


def degerlendir(W, b, X, y):
    P = softmax(X @ W + b)
    kayip = float(-np.log(P[np.arange(len(y)), y]).mean())
    dogruluk = float((P.argmax(axis=1) == y).mean())
    return kayip, dogruluk
