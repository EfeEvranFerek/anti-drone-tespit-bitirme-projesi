"""Üçgenleme bağlantısı ve sayısal Jacobian.

Analizde üçgenleme YALNIZ Berkay'ın olcum.py içindeki Stereo.ucgenle ile yapılır (deney yazılımıyla aynı fonksiyon).
  st = Stereo(".../B100/stereo")  -> stereo.yaml'ı okur (K1 D1 K2 D2 R T E, T mm)
  p, mesafe, epi = st.ucgenle(uL, vL, uR, vR)   # ham piksel, p = [x, y, z] m, orijin iki optik merkezin ortası
Bu dosyadaki `Izdusum` yalnız sahte veri üretmek içindir (metre).
"""
from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def berkay_stereo(stereo_yolu, olcum_klasoru):
    """Berkay'ın Stereo nesnesi. olcum_klasoru: olcum.py, kalibrasyon.py, kamera.py'nin olduğu klasör."""
    k = str(Path(olcum_klasoru).resolve())
    if k not in sys.path:
        sys.path.insert(0, k)
    olcum = importlib.import_module("olcum")
    return olcum.Stereo(str(stereo_yolu))


def ucgenleyici(st):
    """Berkay'ın skaler ucgenle'sini vektörel yapar: (uL, vL, uR, vR) dizileri -> (N, 3) metre."""
    def f(uL, vL, uR, vR):
        return np.array([st.ucgenle(float(a), float(b), float(c), float(d))[0]
                         for a, b, c, d in zip(np.atleast_1d(uL), np.atleast_1d(vL),
                                               np.atleast_1d(uR), np.atleast_1d(vR))])
    return f


def jacobian(ucgenle, piksel: np.ndarray, h: float = 0.01) -> np.ndarray:
    """Merkezi fark ile (N, 3, 4) Jacobian; piksel (N, 4) = [uL, vL, uR, vR]."""
    piksel = np.asarray(piksel, float).reshape(-1, 4)
    J = np.empty((piksel.shape[0], 3, 4))
    for k in range(4):
        a = piksel.copy(); a[:, k] += h
        b = piksel.copy(); b[:, k] -= h
        J[:, :, k] = (ucgenle(*a.T) - ucgenle(*b.T)) / (2 * h)
    return J


@dataclass
class Izdusum:
    """Sahte veri için kamera modeli. Sol kamera çerçevesi, metre; X_R = R·X_L + T."""
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray
    T: np.ndarray

    def izdusur(self, X):
        X = np.asarray(X, float).reshape(-1, 3)
        pL, _ = cv2.projectPoints(X, np.zeros(3), np.zeros(3), self.K1, self.D1)
        rv, _ = cv2.Rodrigues(self.R)
        pR, _ = cv2.projectPoints(X, rv, self.T.reshape(3), self.K2, self.D2)
        return np.hstack([pL.reshape(-1, 2), pR.reshape(-1, 2)])

    def yaml_yaz(self, yol, rms=0.6):
        """Berkay'ın kalibrasyon.py biçiminde (FileStorage, T mm)."""
        T_mm = self.T.reshape(3, 1) * 1000
        tx = np.array([[0, -T_mm[2, 0], T_mm[1, 0]], [T_mm[2, 0], 0, -T_mm[0, 0]], [-T_mm[1, 0], T_mm[0, 0], 0]])
        E = tx @ self.R
        F = np.linalg.inv(self.K2).T @ E @ np.linalg.inv(self.K1)
        fs = cv2.FileStorage(str(yol), cv2.FILE_STORAGE_WRITE)
        for ad, v in (("K1", self.K1), ("D1", self.D1.reshape(1, 5)), ("K2", self.K2), ("D2", self.D2.reshape(1, 5)),
                      ("R", self.R), ("T", T_mm), ("E", E), ("F", F / F[2, 2])):
            fs.write(ad, np.asarray(v, float))
        for ad, v in (("genislik", 1280.0), ("yukseklik", 720.0), ("rms", rms),
                      ("baz_mm", float(np.linalg.norm(T_mm))), ("cift", 35.0), ("kare_mm", 30.0)):
            fs.write(ad, v)
        fs.write("tarih", "2026-12-21T10:00:00")
        fs.release()
