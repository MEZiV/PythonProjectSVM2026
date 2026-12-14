""" SVM z przyblizeniem jadra RBF przez losowe cechy Fouriera (RFF).
"""
import numpy as np
from threadpoolctl import threadpool_limits
from svm_liniowy import MySVM, argumenty, cechy_wejsciowe, raport, wczytaj_dane


class MapaRBF:
    """z_j(x) = sqrt(2/D) cos(x @ omega_j + faza_j)."""

    def __init__(self, liczba_cech, mnoznik_gamma, seed=42):
        if liczba_cech < 1 or mnoznik_gamma <= 0:
            raise ValueError("Liczba cech i mnoznik gamma musza byc dodatnie.")
        self.D = liczba_cech
        self.mnoznik_gamma = mnoznik_gamma
        self.seed = seed

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        self.gamma = self.mnoznik_gamma / (X.shape[1] * X.var(dtype=np.float64))
        self.omega = rng.standard_normal((X.shape[1], self.D), dtype=np.float32)
        self.omega *= np.sqrt(2 * self.gamma)
        self.faza = rng.uniform(0, 2 * np.pi, self.D).astype(np.float32)
        return self

    def transform(self, X):
        wynik = np.empty((len(X), self.D), dtype=np.float32)
        for start in range(0, len(X), 512):
            blok = wynik[start:start + 512]
            np.matmul(X[start:start + 512], self.omega, out=blok)
            blok += self.faza
            np.cos(blok, out=blok)
            blok *= np.sqrt(2 / self.D)
        return wynik


def main():
    parser = argumenty(__doc__)
    parser.add_argument("--liczba-cech", type=int, default=3072)
    parser.add_argument("--mnoznik-gamma", type=float, default=1.0)
    args = parser.parse_args()
    X, y, V, v, test, t = wczytaj_dane(args.npz)
    X = cechy_wejsciowe(X, args.cechy)
    mapa = MapaRBF(args.liczba_cech, args.mnoznik_gamma).fit(X)
    print(f"SVM RBF | wejscie: {args.cechy} | D={mapa.D}, gamma={mapa.gamma:.6g} | "
          f"podziaĹ: {len(y)}/{len(v)}/{len(t)}", flush=True)
    Z = mapa.transform(X)
    del X
    Z_val = mapa.transform(cechy_wejsciowe(V, args.cechy))
    del V
    model = MySVM(args.epoki, krok=0.4, regularyzacja=1e-5, skala_kroku_wag=24)
    model.fit(Z, y, Z_val, v)
    del Z, Z_val
    raport(model, mapa.transform(cechy_wejsciowe(test, args.cechy)), t, test,
           not args.bez_wykresow)


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        main()