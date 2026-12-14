
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits


def argumenty(opis):
    parser = argparse.ArgumentParser(description=opis)
    parser.add_argument("--npz", help="Plik MNIST w formacie Keras (domyĹlnie mnist.npz obok skryptu).")
    parser.add_argument("--cechy", choices=["piksele", "hog"], default="hog")
    parser.add_argument("--epoki", type=int, default=24)
    parser.add_argument("--bez-wykresow", action="store_true")
    return parser


def wczytaj_mnist(plik=None):
    """Wczytuje surowe piksele i etykiety. Przy pierwszym uĹźyciu zapisuje MNIST."""
    sciezka = Path(plik) if plik is not None else Path(__file__).resolve().with_name("mnist.npz")
    if plik is not None or sciezka.exists():
        print(f"WczytujÄ MNIST z {sciezka}", flush=True)
        with np.load(sciezka, allow_pickle=False) as dane:
            X = np.concatenate([dane["x_train"], dane["x_test"]]).reshape(-1, 784)
            y = np.concatenate([dane["y_train"], dane["y_test"]])
        return X, y

    print("Pobieram MNIST z OpenML...", flush=True)
    X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True, cache=False)
    obrazy = X.astype(np.uint8).reshape(-1, 28, 28)
    y = y.astype(np.uint8)
    # W zbiorze OpenML pierwsze 60 000 obrazĂłw to oryginalny zbiĂłr treningowy MNIST.
    # Dopiero po peĹnym zapisie udostÄpniamy plik pozostaĹym skryptom.
    with NamedTemporaryFile(dir=sciezka.parent, delete=False) as tmp:
        tymczasowy = Path(tmp.name)
    try:
        with tymczasowy.open("wb") as plik_npz:
            np.savez_compressed(plik_npz, x_train=obrazy[:60000], y_train=y[:60000],
                                x_test=obrazy[60000:], y_test=y[60000:])
        tymczasowy.replace(sciezka)
    finally:
        tymczasowy.unlink(missing_ok=True)
    print(f"Zapisano MNIST w {sciezka}", flush=True)
    return obrazy.reshape(-1, 784), y


def wczytaj_dane(plik):
    X, y = wczytaj_mnist(plik)
    X = X.astype(np.float32) / 255
    y = y.astype(np.int64)
    # 75/15/10 - podzial zbioru mnist
    X_tr, X_reszta, y_tr, y_reszta = train_test_split(
        X, y, train_size=0.75, stratify=y, random_state=42)
    X_val, X_te, y_val, y_te = train_test_split(
        X_reszta, y_reszta, test_size=0.4, stratify=y_reszta, random_state=42)
    return X_tr, y_tr, X_val, y_val, X_te, y_te


def cechy_hog(X):
    """HOG: komorki 4x4, bloki 2x2, 9 kierunkow."""
    wynik = np.empty((len(X), 6 * 6 * 4 * 9), dtype=np.float32)
    for start in range(0, len(X), 256):
        obrazy = X[start:start + 256].reshape(-1, 28, 28)
        gy, gx = np.gradient(obrazy, axis=(1, 2))
        sila = np.hypot(gx, gy)
        kierunek = np.mod(np.arctan2(gy, gx), np.pi) * (9 / np.pi)
        dolny = np.floor(kierunek).astype(np.int32)
        udzial = kierunek - dolny
        hist = np.empty((len(obrazy), 7, 7, 9), dtype=np.float32)
        for k in range(9):
            waga = (dolny % 9 == k) * (1 - udzial) + ((dolny + 1) % 9 == k) * udzial
            hist[..., k] = (sila * waga).reshape(-1, 7, 4, 7, 4).sum(axis=(2, 4))
        bloki = []
        for i in range(6):
            for j in range(6):
                blok = hist[:, i:i + 2, j:j + 2].reshape(len(obrazy), -1)
                blok = blok / np.sqrt((blok**2).sum(axis=1, keepdims=True) + 1e-6)
                bloki.append(blok)
        wynik[start:start + len(obrazy)] = np.concatenate(bloki, axis=1)
    return wynik


def cechy_wejsciowe(X, rodzaj):
    return X if rodzaj == "piksele" else cechy_hog(X)


class MySVM:
    """L2-SVM: dziesiec zadan binarnych z kwadratowa strata  L^2."""

    def __init__(self, epoki, krok, regularyzacja, batch_size=256, skala_kroku_wag=1.0):
        self.epoki = epoki
        self.krok = krok
        self.reg = regularyzacja
        self.batch_size = batch_size
        self.skala_kroku_wag = skala_kroku_wag

    def decision_function(self, X):
        return X @ self.W + self.b

    def predict(self, X):
        return self.decision_function(X).argmax(axis=1)

    @staticmethod
    def etykiety(y):
        return np.where(y[:, None] == np.arange(10), 1, -1).astype(np.float32)

    def gradient(self, X, T):
        # J = reg/2 * ||W||Â˛ + 1/n * suma_ik max(0, 1 - T_ik*s_ik)Â˛
        naruszenie = np.maximum(0, 1 - T * self.decision_function(X))
        d_scores = (-2 / len(X)) * T * naruszenie
        return X.T @ d_scores + self.reg * self.W, d_scores.sum(axis=0)

    def ocena(self, X, y, T):
        scores = self.decision_function(X)
        hinge = np.maximum(0, 1 - T * scores)
        strata = (hinge**2).sum(axis=1).mean() + self.reg / 2 * (self.W**2).sum()
        return float(strata), float(np.mean(scores.argmax(axis=1) == y))

    def fit(self, X, y, X_val, y_val):
        if self.epoki < 1:
            raise ValueError("Liczba epok musi byc dodatnia.")
        rng = np.random.default_rng(42)
        self.W = np.zeros((X.shape[1], 10), dtype=np.float32)
        self.b = np.zeros(10, dtype=np.float32)
        T, T_val = self.etykiety(y), self.etykiety(y_val)
        self.historia = []
        najlepszy = (-1.0, -np.inf)
        for epoka in range(1, self.epoki + 1):
            kolejnosc = rng.permutation(len(X))
            krok = self.krok / np.sqrt(epoka)
            for start in range(0, len(y), self.batch_size):
                idx = kolejnosc[start:start + self.batch_size]
                gW, gb = self.gradient(X[idx], T[idx])
                self.W -= krok * self.skala_kroku_wag * gW
                self.b -= krok * gb
            lt, at = self.ocena(X, y, T)
            lv, av = self.ocena(X_val, y_val, T_val)
            self.historia.append((lt, lv, at, av))
            print(f"Epoka {epoka:2d} | strata {lt:.4f}/{lv:.4f} | "
                  f"trafnosc trening/walidacja {at:.2%}/{av:.2%}", flush=True)
            if (av, -lv) > najlepszy:
                najlepszy = av, -lv
                w_best, b_best = self.W.copy(), self.b.copy()
                self.najlepsza_epoka = epoka
        self.W, self.b = w_best, b_best
        return self


def raport(model, Z_test, y_test, obrazy, wykresy):
    pred = model.predict(Z_test)
    print(f"Wybrana epoka: {model.najlepsza_epoka}")
    print(f"Trafnosc testowa: {np.mean(pred == y_test):.2%}")
    print(classification_report(y_test, pred, digits=4, zero_division=0))
    if not wykresy:
        return
    import matplotlib.pyplot as plt
    lt, lv, at, av = np.asarray(model.historia).T
    epoki = np.arange(1, len(lt) + 1)
    fig, osie = plt.subplots(1, 2, figsize=(10, 4))
    for ax, trening, wal, opis in zip(osie, [lt, at], [lv, av], ["Funkcja celu", "TrafnoĹÄ"]):
        ax.plot(epoki, trening, label="Trening")
        ax.plot(epoki, wal, label="Walidacja")
        ax.axvline(model.najlepsza_epoka, color="grey", linestyle=":")
        ax.set(xlabel="Epoka", ylabel=opis)
        ax.legend()
    fig.tight_layout()
    ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues", values_format="d")
    fig, osie = plt.subplots(2, 5, figsize=(10, 5))
    for i, ax in enumerate(osie.flat):
        ax.imshow(obrazy[i].reshape(28, 28), cmap="gray")
        ax.set_title(f"Cyfra {y_test[i]} -> {pred[i]}")
        ax.axis("off")
    fig.tight_layout()
    plt.show()


def main():
    args = argumenty(__doc__).parse_args()
    X, y, V, v, test, t = wczytaj_dane(args.npz)
    print(f"SVM liniowy | cechy: {args.cechy} | podzial: {len(y)}/{len(v)}/{len(t)}")
    X = cechy_wejsciowe(X, args.cechy)
    V = cechy_wejsciowe(V, args.cechy)
    model = MySVM(args.epoki, krok=0.02 if args.cechy == "piksele" else 0.16,
                  regularyzacja=1e-4)
    model.fit(X, y, V, v)
    raport(model, cechy_wejsciowe(test, args.cechy), t, test, not args.bez_wykresow)


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        main()