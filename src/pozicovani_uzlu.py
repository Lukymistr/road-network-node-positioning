"""Rozmístění uzlů dopravní sítě bez známých souřadnic (net -> node).

Ze souboru úseků ve formátu TNTP (*_net.tntp) vytvoří soubor uzlů (*_node.tntp)
se souřadnicemi, které vzniknou jen z topologie sítě a délek úseků. Výsledkem je
relativní mapa: poloha, natočení a zrcadlení sítě nejsou určené. Implementuje
dvě metody vybrané v kapitole 2 bakalářské práce.

Pivot MDS + sparse SM (--method pivotmds-sm)
--------------------------------------------
1. Strategií maxmin se vybere k pivotů (první náhodně, každý další je uzel
   nejvzdálenější od dosud vybraných) a Dijkstrovým algoritmem se spočtou
   vzdálenosti d_ip všech uzlů k pivotům.
2. Pivot MDS (Brandes a Pich): z matice čtverců vzdáleností k pivotům se
   dvojitým centrováním sestaví matice C (n x k). Souřadnice jsou X = C v_1,2,
   kde v_1, v_2 jsou vlastní vektory malé matice C^T C ke dvěma největším
   vlastním číslům. Měřítko se upraví koeficientem
   gamma = sum(r) / sum(r^2), r = ||x_i - x_p|| / d_ip.
3. Majorizace řídkého stresu (Gansner et al., model Ortmanna et al.): do stresu
   vstupují jen hrany a dvojice uzel-pivot, s vahami w = d^-2. V každé iteraci
   se řeší soustava L^w X = L^Z X, a to přímo: uzly se rozdělí na nepivotní Q
   a pivoty P, matice L_QQ je řídká (rozloží se jednou, scipy splu) a pro pivoty
   se řeší Schurův doplněk S = L_PP - W_Q^T L_QQ^-1 W_Q velikosti k x k
   (Choleského rozklad). Stres klesá monotónně; výpočet končí, když jeho
   relativní změna klesne pod 1e-4, nejvýše po 200 iteracích.

Sparse SGD (--method sparse-sgd)
--------------------------------
1. Strategií max/min random sp se vybere k pivotů (další pivot náhodně
   s pravděpodobností úměrnou vzdálenosti k nejbližšímu vybranému pivotu)
   a spočtou se vzdálenosti k nim.
2. Dvojice uzel-pivot dostanou upravené váhy w'_ip = s / d_ip^2 (Ortmann et al.),
   kde s je počet uzlů oblasti pivotu p (uzlů, jimž je p nejbližším pivotem),
   které jsou od p blíž než d_ip / 2. Hrany mají váhy d^-2.
3. Z náhodného rozmístění se řídký stres minimalizuje stochastickým gradientním
   sestupem (Zheng et al.): 15 iterací, v každé se všechny členy zpracují jednou
   v náhodném pořadí; dvojice (i, j) se posune o mu * (||x_i - x_j|| - d_ij) / 2
   s mu = min(w * eta, 1) a délka kroku eta klesá exponenciálně
   od 1 / w_min do 0,1 / w_max. U dvojice uzel-pivot se posouvá jen uzel.
4. Výsledek se doladí lokálními aktualizacemi (Gauss-Seidel po uzlech),
   dokud stres klesá.
Vejde-li se plný model do paměťového limitu (k >= n), použije se plný stres.

Společné
--------
* Síť se bere jako neorientovaná: hrana existuje, vede-li úsek aspoň jedním
  směrem, a její délka je kratší z obou směrů. Nulové délky se nahradí
  tisícinou mediánu délek.
* Zóny (uzly s číslem menším než <FIRST THRU NODE>) jsou umělé centroidy
  s konektory. Rozmístí se jen průjezdná síť a každá zóna se pak umístí do těžiště
  uzlů, ke kterým je připojená (--keep-zones toto vypne).
* Nesouvislé komponenty se rozmístí zvlášť a položí vedle sebe.
* Počet pivotů: --pivots K, nebo --mem-mb M (k se odvodí z paměťového limitu).
  Bez obojího se použije k = 200, které se v experimentu ukázalo jako vhodné
  pro obě metody.

Použití
-------
  python pozicovani_uzlu.py vstup_net.tntp vystup_node.tntp --method pivotmds-sm
  python pozicovani_uzlu.py vstup_net.tntp vystup_node.tntp --method sparse-sgd --pivots 400
  python pozicovani_uzlu.py vstup_net.tntp vystup_node.tntp --method sparse-sgd --mem-mb 128

Závislosti: numpy, scipy, numba (pip install numpy scipy numba).
"""
import argparse
import math
import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from numba import njit
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu

TOL = 1e-4        # relativní změna stresu pro zastavení
MAX_ITER = 200    # nejvýše iterací majorizace / lokálních aktualizací
SGD_ITERS = 15    # počet iterací SGD (Zheng et al.)
SGD_EPS = 0.1     # konečná délka kroku SGD je SGD_EPS / w_max
VYCHOZI_PIVOTY = 200


# ----------------------------------------------------------------------------
# Vstup a výstup
# ----------------------------------------------------------------------------
def read_net(path):
    """Načte úseky TNTP. Vrací (ids, ei, ej, el) pro neorientovaný graf."""
    best = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("<") or s.startswith("~"):
                continue
            tok = s.replace(";", " ").split()
            if len(tok) < 5:
                continue
            try:
                u = int(float(tok[0]))
                v = int(float(tok[1]))
                length = float(tok[3])
                fftt = float(tok[4])
            except ValueError:
                continue
            if u == v:
                continue
            if not length > 0:
                length = fftt if fftt > 0 else float("nan")
            key = (u, v) if u < v else (v, u)
            old = best.get(key)
            if old is None or math.isnan(old) or (length < old):
                best[key] = length
    keys = np.array(list(best.keys()), dtype=np.int64).reshape(-1, 2)
    lens = np.array(list(best.values()), dtype=np.float64)
    pos = lens[np.isfinite(lens) & (lens > 0)]
    eps = 1e-3 * (np.median(pos) if pos.size else 1.0)
    lens[~(np.isfinite(lens) & (lens > 0))] = eps
    ids = np.unique(keys)
    index = {int(v): i for i, v in enumerate(ids)}
    ei = np.array([index[int(a)] for a in keys[:, 0]], dtype=np.int64)
    ej = np.array([index[int(b)] for b in keys[:, 1]], dtype=np.int64)
    return ids, ei, ej, lens


def write_node(path, ids, X):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("Node\tX\tY\t;\n")
        for nid, (x, y) in zip(ids, X):
            f.write(f"{int(nid)}\t{x:.6f}\t{y:.6f}\t;\n")


def read_first_thru(path):
    """Vrátí <FIRST THRU NODE> z hlavičky TNTP (uzly s menším číslem jsou zóny), jinak 1."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "FIRST THRU NODE" in line.upper():
                try:
                    return int(line.split(">")[1].split()[0])
                except (IndexError, ValueError):
                    return 1
            if "END OF METADATA" in line.upper():
                break
    return 1


def build_csr(n, ei, ej, el):
    A = sp.coo_matrix((np.r_[el, el], (np.r_[ei, ej], np.r_[ej, ei])), shape=(n, n))
    return A.tocsr()

# ----------------------------------------------------------------------------
# Výběr pivotů
# ----------------------------------------------------------------------------
def pivots_maxmin(G, k, rng):
    n = G.shape[0]
    D = np.empty((k, n))
    p = int(rng.integers(n))
    piv = []
    mind = np.full(n, np.inf)
    for a in range(k):
        piv.append(p)
        D[a] = dijkstra(G, indices=p)
        np.minimum(mind, D[a], out=mind)
        p = int(np.argmax(mind))
    return np.array(piv, dtype=np.int64), D


def pivots_maxmin_random(G, k, rng):
    """max/min random sp: další pivot náhodně s pravděpodobností úměrnou
    vzdálenosti k nejbližšímu dosud vybranému pivotu."""
    n = G.shape[0]
    D = np.empty((k, n))
    p = int(rng.integers(n))
    piv = []
    mind = np.full(n, np.inf)
    for a in range(k):
        piv.append(p)
        D[a] = dijkstra(G, indices=p)
        np.minimum(mind, D[a], out=mind)
        tot = mind.sum()
        if a + 1 < k:
            if not tot > 0:
                D = D[: a + 1]
                break
            p = int(rng.choice(n, p=mind / tot))
    return np.array(piv, dtype=np.int64), D

# ----------------------------------------------------------------------------
# Numba jádra: stres, pravá strana majorizace, SGD, lokální aktualizace
# ----------------------------------------------------------------------------
@njit(cache=True)
def _rhs(X, ti, tj, td, tw, H):
    H[:] = 0.0
    for t in range(ti.shape[0]):
        i = ti[t]
        j = tj[t]
        dx = X[i, 0] - X[j, 0]
        dy = X[i, 1] - X[j, 1]
        dist = math.sqrt(dx * dx + dy * dy)
        if dist > 1e-12:
            c = tw[t] * td[t] / dist
            H[i, 0] += c * dx
            H[i, 1] += c * dy
            H[j, 0] -= c * dx
            H[j, 1] -= c * dy


@njit(cache=True)
def _stress_terms(X, ti, tj, td, tw):
    s = 0.0
    for t in range(ti.shape[0]):
        dx = X[ti[t], 0] - X[tj[t], 0]
        dy = X[ti[t], 1] - X[tj[t], 1]
        r = math.sqrt(dx * dx + dy * dy) - td[t]
        s += tw[t] * r * r
    return s


@njit(cache=True)
def _stress_sparse(X, ei, ej, el, piv, Dt, Wt):
    s = 0.0
    for t in range(ei.shape[0]):
        dx = X[ei[t], 0] - X[ej[t], 0]
        dy = X[ei[t], 1] - X[ej[t], 1]
        r = math.sqrt(dx * dx + dy * dy) - el[t]
        s += r * r / (el[t] * el[t])
    n, k = Dt.shape
    for i in range(n):
        for a in range(k):
            w = Wt[i, a]
            if w > 0.0:
                p = piv[a]
                dx = X[i, 0] - X[p, 0]
                dy = X[i, 1] - X[p, 1]
                r = math.sqrt(dx * dx + dy * dy) - Dt[i, a]
                s += w * r * r
    return s


@njit(cache=True)
def _stress_full(X, D):
    n = D.shape[0]
    s = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d = D[i, j]
            if d > 0.0:
                dx = X[i, 0] - X[j, 0]
                dy = X[i, 1] - X[j, 1]
                r = math.sqrt(dx * dx + dy * dy) - d
                s += r * r / (d * d)
    return s


@njit(cache=True)
def _shuffle(a, seed):
    np.random.seed(seed)
    for i in range(a.shape[0] - 1, 0, -1):
        j = np.random.randint(0, i + 1)
        t = a[i]
        a[i] = a[j]
        a[j] = t


@njit(cache=True)
def _sgd_sparse(X, ei, ej, el, piv, Dt, Wt, codes, etas, seed):
    m = ei.shape[0]
    n, k = Dt.shape
    for it in range(etas.shape[0]):
        eta = etas[it]
        _shuffle(codes, seed + it)
        for c in codes:
            if c < m:
                i = ei[c]
                j = ej[c]
                d = el[c]
                w = 1.0 / (d * d)
                mu = w * eta
                if mu > 1.0:
                    mu = 1.0
                dx = X[i, 0] - X[j, 0]
                dy = X[i, 1] - X[j, 1]
                dist = math.sqrt(dx * dx + dy * dy)
                if dist < 1e-12:
                    continue
                r = mu * (dist - d) / (2.0 * dist)
                X[i, 0] -= r * dx
                X[i, 1] -= r * dy
                X[j, 0] += r * dx
                X[j, 1] += r * dy
            else:
                c2 = c - m
                i = c2 // k
                a = c2 % k
                w = Wt[i, a]
                if w <= 0.0:
                    continue
                p = piv[a]
                d = Dt[i, a]
                mu = w * eta
                if mu > 1.0:
                    mu = 1.0
                dx = X[i, 0] - X[p, 0]
                dy = X[i, 1] - X[p, 1]
                dist = math.sqrt(dx * dx + dy * dy)
                if dist < 1e-12:
                    continue
                r = mu * (dist - d) / dist        # hýbe se jen uzel i
                X[i, 0] -= r * dx
                X[i, 1] -= r * dy


@njit(cache=True)
def _sgd_full(X, D, codes, etas, seed):
    n = D.shape[0]
    for it in range(etas.shape[0]):
        eta = etas[it]
        _shuffle(codes, seed + it)
        for c in codes:
            i = c // n
            j = c % n
            d = D[i, j]
            if d <= 0.0:
                continue
            mu = eta / (d * d)
            if mu > 1.0:
                mu = 1.0
            dx = X[i, 0] - X[j, 0]
            dy = X[i, 1] - X[j, 1]
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 1e-12:
                continue
            r = mu * (dist - d) / (2.0 * dist)
            X[i, 0] -= r * dx
            X[i, 1] -= r * dy
            X[j, 0] += r * dx
            X[j, 1] += r * dy


@njit(cache=True)
def _localmaj_sparse(X, indptr, nbr, nlen, piv, Dt, Wt):
    n, k = Dt.shape
    for i in range(n):
        sw = 0.0
        sx = 0.0
        sy = 0.0
        xi = X[i, 0]
        yi = X[i, 1]
        for e in range(indptr[i], indptr[i + 1]):
            j = nbr[e]
            d = nlen[e]
            w = 1.0 / (d * d)
            dx = xi - X[j, 0]
            dy = yi - X[j, 1]
            dist = math.sqrt(dx * dx + dy * dy)
            sw += w
            if dist > 1e-12:
                sx += w * (X[j, 0] + d * dx / dist)
                sy += w * (X[j, 1] + d * dy / dist)
            else:
                sx += w * X[j, 0]
                sy += w * X[j, 1]
        for a in range(k):
            w = Wt[i, a]
            if w <= 0.0:
                continue
            p = piv[a]
            d = Dt[i, a]
            dx = xi - X[p, 0]
            dy = yi - X[p, 1]
            dist = math.sqrt(dx * dx + dy * dy)
            sw += w
            if dist > 1e-12:
                sx += w * (X[p, 0] + d * dx / dist)
                sy += w * (X[p, 1] + d * dy / dist)
            else:
                sx += w * X[p, 0]
                sy += w * X[p, 1]
        if sw > 0.0:
            X[i, 0] = sx / sw
            X[i, 1] = sy / sw


@njit(cache=True)
def _localmaj_full(X, D):
    n = D.shape[0]
    for i in range(n):
        sw = 0.0
        sx = 0.0
        sy = 0.0
        xi = X[i, 0]
        yi = X[i, 1]
        for j in range(n):
            d = D[i, j]
            if j == i or d <= 0.0:
                continue
            w = 1.0 / (d * d)
            dx = xi - X[j, 0]
            dy = yi - X[j, 1]
            dist = math.sqrt(dx * dx + dy * dy)
            sw += w
            if dist > 1e-12:
                sx += w * (X[j, 0] + d * dx / dist)
                sy += w * (X[j, 1] + d * dy / dist)
            else:
                sx += w * X[j, 0]
                sy += w * X[j, 1]
        if sw > 0.0:
            X[i, 0] = sx / sw
            X[i, 1] = sy / sw

# ----------------------------------------------------------------------------
# Metoda 1: Pivot MDS + sparse SM
# ----------------------------------------------------------------------------
def pivotmds_sparse_sm(G, ei, ej, el, k, rng, info):
    """Pivot MDS + sparse SM pro jednu souvislou komponentu.

    1. maxmin pivoty a vzdálenosti od nich (Dijkstra),
    2. Pivot MDS: dvojitě centrovaná matice C (n x k), vlastní vektory C^T C,
       X = C v, přeškálování koeficientem gamma,
    3. majorizace řídkého stresu (hrany + dvojice uzel-pivot, váhy d^-2):
       soustava L^w X = L^Z X se řeší přímo přes Schurův doplněk
       (řídký rozklad L_QQ, hustý Choleského rozklad S velikosti k x k),
       dokud relativní změna stresu neklesne pod TOL.
    """
    n = G.shape[0]
    max_iter = MAX_ITER
    k = max(2, min(k, n))
    t0 = time.perf_counter()
    piv, D = pivots_maxmin(G, k, rng)
    t1 = time.perf_counter()
    # Pivot MDS: dvojité centrování čtverců vzdáleností k pivotům (rovnice 2.9)
    Dsq = D.T ** 2
    C = -0.5 * (Dsq - Dsq.mean(0)[None, :] - Dsq.mean(1)[:, None] + Dsq.mean())
    del Dsq
    _, V = np.linalg.eigh(C.T @ C)          # vlastní vektory malé matice k x k
    X = C @ V[:, ::-1][:, :2]                # dvě největší vlastní čísla
    del C
    # přeškálování koeficientem gamma (dvojice uzel-pivot, váhy d^-2)
    num = 0.0
    den = 0.0
    for a in range(k):
        d = D[a]
        msk = d > 0
        r = np.hypot(X[msk, 0] - X[piv[a], 0], X[msk, 1] - X[piv[a], 1]) / d[msk]
        num += r.sum()
        den += (r * r).sum()
    if den > 0 and num > 0:
        X *= num / den
    # členy řídkého modelu: hrany + dvojice uzel-pivot (bez sousedů pivotu)
    ti = [ei]
    tj = [ej]
    td = [el]
    for a in range(k):
        p = piv[a]
        msk = np.ones(n, dtype=bool)
        msk[p] = False
        msk[G.indices[G.indptr[p]:G.indptr[p + 1]]] = False
        idx = np.nonzero(msk)[0]
        ti.append(idx)
        tj.append(np.full(idx.size, p, dtype=np.int64))
        td.append(D[a, idx])
    del D
    ti = np.concatenate(ti)
    tj = np.concatenate(tj)
    td = np.concatenate(td)
    tw = 1.0 / (td * td)
    # bloky L^w: Q = nepivotní uzly, P = pivoty
    diag = np.bincount(ti, tw, n) + np.bincount(tj, tw, n)
    isP = np.zeros(n, dtype=bool)
    isP[piv] = True
    pidx = np.full(n, -1, dtype=np.int64)
    pidx[piv] = np.arange(k)
    Q = np.nonzero(~isP)[0]
    qidx = np.full(n, -1, dtype=np.int64)
    qidx[Q] = np.arange(Q.size)
    nq = Q.size
    LPP = np.zeros((k, k))
    LPP[np.arange(k), np.arange(k)] = diag[piv]
    bothP = isP[ti] & isP[tj]
    np.add.at(LPP, (pidx[ti[bothP]], pidx[tj[bothP]]), -tw[bothP])
    np.add.at(LPP, (pidx[tj[bothP]], pidx[ti[bothP]]), -tw[bothP])
    t2 = time.perf_counter()
    if nq > 0:
        bothQ = ~isP[ti] & ~isP[tj]
        rq = qidx[ti[bothQ]]
        cq = qidx[tj[bothQ]]
        LQQ = sp.coo_matrix((np.r_[-tw[bothQ], -tw[bothQ], diag[Q]],
                             (np.r_[rq, cq, np.arange(nq)], np.r_[cq, rq, np.arange(nq)])),
                            shape=(nq, nq)).tocsc()
        WQ = np.zeros((nq, k), order="F")
        m1 = ~isP[ti] & isP[tj]
        np.add.at(WQ, (qidx[ti[m1]], pidx[tj[m1]]), tw[m1])
        m2 = isP[ti] & ~isP[tj]
        np.add.at(WQ, (qidx[tj[m2]], pidx[ti[m2]]), tw[m2])
        lu = splu(LQQ)
        info["fill_nnz"] = int(lu.L.nnz + lu.U.nnz)
        M = lu.solve(WQ)
        S = LPP - WQ.T @ M
        del WQ
    else:
        lu = None
        M = None
        S = LPP
        info["fill_nnz"] = 0
    S = S + np.mean(np.diag(S)) * np.ones((k, k))
    cho = sla.cho_factor(S)
    t3 = time.perf_counter()
    H = np.zeros((n, 2))
    stress = _stress_terms(X, ti, tj, td, tw)
    it = 0
    for it in range(1, max_iter + 1):
        _rhs(X, ti, tj, td, tw, H)
        if nq > 0:
            HQ = H[Q]
            xP = sla.cho_solve(cho, H[piv] + M.T @ HQ)
            xQ = lu.solve(np.ascontiguousarray(HQ)) + M @ xP
            X[Q] = xQ
        else:
            xP = sla.cho_solve(cho, H[piv])
        X[piv] = xP
        X -= X.mean(0)
        new = _stress_terms(X, ti, tj, td, tw)
        done = abs(stress - new) <= TOL * max(stress, 1e-300)
        stress = new
        if done:
            break
    t4 = time.perf_counter()
    info["t_pivots"] += t1 - t0
    info["t_init"] += t2 - t1
    info["t_factor"] += t3 - t2
    info["t_optimize"] += t4 - t3
    info["iters"] = max(info["iters"], it)
    info["k"] = max(info["k"], k)
    info["terms"] += int(ti.size)
    return X

# ----------------------------------------------------------------------------
# Metoda 2: Sparse SGD
# ----------------------------------------------------------------------------
def _etas(wmin, wmax):
    emax = 1.0 / wmin
    emin = SGD_EPS / wmax
    lam = math.log(emax / emin) / (SGD_ITERS - 1)
    return emax * np.exp(-lam * np.arange(SGD_ITERS))


def sparse_sgd(G, ei, ej, el, k, rng, info, seed):
    """Sparse SGD pro jednu souvislou komponentu.

    1. pivoty max/min random sp a vzdálenosti od nich (Dijkstra),
    2. upravené váhy dvojic uzel-pivot w'_ip = s / d_ip^2 (Ortmann et al.),
       kde s je počet uzlů oblasti pivotu p bližších než d_ip / 2,
    3. z náhodného rozmístění stochastický gradientní sestup (Zheng et al.):
       15 iterací, v každé všechny členy (hrany a dvojice uzel-pivot)
       v náhodném pořadí, délka kroku klesá exponenciálně,
    4. doladění lokálními aktualizacemi (Gauss-Seidel po uzlech), dokud stres klesá.
    Je-li k >= n (plný model se vešel do paměťového limitu), použije se plný stres.
    """
    n = G.shape[0]
    t0 = time.perf_counter()
    X = rng.random((n, 2))
    if k >= n:
        D = dijkstra(G)
        t1 = time.perf_counter()
        iu = np.triu_indices(n, 1)
        codes = (iu[0] * n + iu[1]).astype(np.int64)
        del iu
        dpos = D[D > 0]
        etas = _etas(1.0 / dpos.max() ** 2, 1.0 / dpos.min() ** 2)
        del dpos
        t2 = time.perf_counter()
        _sgd_full(X, D, codes, etas, seed)
        del codes
        t3 = time.perf_counter()
        stress = _stress_full(X, D)
        it = 0
        for it in range(1, MAX_ITER + 1):
            _localmaj_full(X, D)
            new = _stress_full(X, D)
            done = abs(stress - new) <= TOL * max(stress, 1e-300)
            stress = new
            if done:
                break
        info["terms"] += n * (n - 1) // 2
    else:
        piv, D = pivots_maxmin_random(G, k, rng)
        k = piv.size
        t1 = time.perf_counter()
        # oblasti pivotů a upravené váhy w'_ip = s / d_ip^2
        reg = np.argmin(D, axis=0)
        Dt = np.ascontiguousarray(D.T)
        Wt = np.zeros((n, k))
        for a in range(k):
            srt = np.sort(D[a, reg == a])
            s = np.searchsorted(srt, D[a] / 2.0, side="right").astype(np.float64)
            with np.errstate(divide="ignore"):
                Wt[:, a] = s / (D[a] * D[a])
            p = piv[a]
            Wt[p, a] = 0.0
            Wt[G.indices[G.indptr[p]:G.indptr[p + 1]], a] = 0.0   # sousedé pivotu
        del D
        Wt[~np.isfinite(Wt)] = 0.0
        m = ei.size
        total = m + n * k
        codes = np.arange(total, dtype=np.int32 if total < 2 ** 31 - 1 else np.int64)
        we = 1.0 / (el * el)
        wpos = Wt[Wt > 0]
        wmin = min(we.min(), wpos.min() if wpos.size else np.inf)
        wmax = max(we.max(), wpos.max() if wpos.size else 0.0)
        del wpos
        etas = _etas(wmin, wmax)
        t2 = time.perf_counter()
        _sgd_sparse(X, ei, ej, el, piv, Dt, Wt, codes, etas, seed)
        del codes
        t3 = time.perf_counter()
        indptr, nbr, nlen = G.indptr, G.indices, G.data
        stress = _stress_sparse(X, ei, ej, el, piv, Dt, Wt)
        it = 0
        for it in range(1, MAX_ITER + 1):
            _localmaj_sparse(X, indptr, nbr, nlen, piv, Dt, Wt)
            new = _stress_sparse(X, ei, ej, el, piv, Dt, Wt)
            done = abs(stress - new) <= TOL * max(stress, 1e-300)
            stress = new
            if done:
                break
        info["terms"] += int(m + int((Wt > 0).sum()))
    t4 = time.perf_counter()
    info["t_pivots"] += t1 - t0
    info["t_init"] += t2 - t1
    info["t_sgd"] += t3 - t2
    info["t_optimize"] += t4 - t3
    info["iters"] = max(info["iters"], it)
    info["k"] = max(info["k"], k)
    return X

# ----------------------------------------------------------------------------
# Počet pivotů z paměťového limitu
# ----------------------------------------------------------------------------
# odhad paměti na jeden člen řídkého modelu (Sparse SGD) a na dvojici plného modelu
BYTES_PER_TERM = 24   # Dt + Wt (float64) + kód členu (int32/int64)
BYTES_FULL = 16       # plná matice D (8 B) + kódy dvojic (8 B / 2) + rezerva
# Pivot MDS + sparse SM: na dvojici uzel-pivot připadá D (8 B), matice M a W_Q
# (2 x 8 B) a člen modelu (ti, tj, td, tw = 32 B), tj. asi 56 B
BYTES_PER_PIVOT_PIVOTMDS = 56


def pocet_pivotu_sgd(n, mem_mb):
    budget = mem_mb * 2 ** 20
    if BYTES_FULL * n * n <= budget:
        return n
    return int(max(2, min(n - 1, budget // (BYTES_PER_TERM * n))))


def pocet_pivotu_pivotmds(n, mem_mb):
    budget = (mem_mb if mem_mb else 256) * 2 ** 20
    return int(max(2, min(n, budget // (BYTES_PER_PIVOT_PIVOTMDS * n))))

# ----------------------------------------------------------------------------
# Rozmístění celé sítě: komponenty a zóny
# ----------------------------------------------------------------------------
def layout(G, ei, ej, el, method, pivots=None, mem_mb=None, seed=1):
    """Rozmístí graf po komponentách souvislosti; komponenty se položí vedle sebe."""
    n = G.shape[0]
    rng = np.random.default_rng(seed)
    info = dict(method=method, k=0, iters=0, terms=0, t_pivots=0.0, t_init=0.0,
                t_factor=0.0, t_sgd=0.0, t_optimize=0.0, fill_nnz=0, full_stress=False)
    ncomp, lab = connected_components(G, directed=False)
    sizes = np.bincount(lab)
    order = np.argsort(-sizes)
    info["components"] = int(ncomp)
    info["lcc_nodes"] = int(sizes.max())
    X = np.zeros((n, 2))
    xoff = 0.0
    for c in order:
        nodes = np.nonzero(lab == c)[0]
        nc = nodes.size
        if nc == 1:
            Xc = np.zeros((1, 2))
        elif nc == 2:
            Xc = np.array([[0.0, 0.0], [G[nodes[0], nodes[1]], 0.0]])
        else:
            loc = np.full(n, -1, dtype=np.int64)
            loc[nodes] = np.arange(nc)
            msk = (lab[ei] == c)
            cei, cej, cel = loc[ei[msk]], loc[ej[msk]], el[msk]
            Gc = G[nodes][:, nodes].tocsr()
            if method == "pivotmds-sm":
                kc = pivots if pivots else pocet_pivotu_pivotmds(nc, mem_mb)
                Xc = pivotmds_sparse_sm(Gc, cei, cej, cel, kc, rng, info)
            else:  # "sparse-sgd"
                kc = min(pivots, nc) if pivots else pocet_pivotu_sgd(nc, mem_mb)
                if kc >= nc and c == order[0]:
                    info["full_stress"] = True
                Xc = sparse_sgd(Gc, cei, cej, cel, kc, rng, info, seed)
        Xc = Xc - Xc.min(0)
        width = Xc[:, 0].max() if nc > 1 else 0.0
        Xc[:, 0] += xoff
        X[nodes] = Xc
        xoff += width + max(1.0, 0.05 * width)
    return X, info


def layout_network(ids, ei, ej, el, method, first_thru=1, keep_zones=False, **kw):
    """Rozmístí síť. Zóny (centroidy, uzly s číslem < first_thru) a jejich
    konektory jsou umělé prvky modelu s délkami, které neodpovídají geometrii.
    Proto se standardně rozmístí jen průjezdná síť a každá zóna se pak umístí
    do těžiště uzlů, ke kterým je připojená."""
    n = ids.size
    zone = ids < first_thru
    if keep_zones or not zone.any() or zone.all():
        X, info = layout(build_csr(n, ei, ej, el), ei, ej, el, method, **kw)
        info["zones_dropped"] = 0
        return X, info
    sub = np.nonzero(~zone)[0]
    loc = np.full(n, -1, dtype=np.int64)
    loc[sub] = np.arange(sub.size)
    m = ~zone[ei] & ~zone[ej]
    si, sj, sl = loc[ei[m]], loc[ej[m]], el[m]
    Xs, info = layout(build_csr(sub.size, si, sj, sl), si, sj, sl, method, **kw)
    X = np.zeros((n, 2))
    X[sub] = Xs
    # zóny do těžiště připojených průjezdných uzlů
    acc = np.zeros((n, 2))
    cnt = np.zeros(n)
    for a, b in ((ei, ej), (ej, ei)):
        mk = zone[a] & ~zone[b]
        np.add.at(acc, a[mk], X[b[mk]])
        np.add.at(cnt, a[mk], 1)
    z = np.nonzero(zone)[0]
    has = cnt[z] > 0
    X[z[has]] = acc[z[has]] / cnt[z[has], None]
    X[z[~has]] = Xs.mean(0)
    info["zones_dropped"] = int(zone.sum())
    return X, info


def warmup():
    """Přeloží (nebo načte z cache) numba jádra na malém grafu."""
    ei = np.array([0, 1, 2], dtype=np.int64)
    ej = np.array([1, 2, 0], dtype=np.int64)
    el = np.ones(3)
    G = build_csr(3, ei, ej, el)
    layout(G, ei, ej, el, "pivotmds-sm", pivots=2, seed=0)
    layout(G, ei, ej, el, "sparse-sgd", mem_mb=1, seed=0)
    layout(G, ei, ej, el, "sparse-sgd", pivots=2, seed=0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("net", help="vstupní soubor úseků TNTP (*_net.tntp)")
    ap.add_argument("node_out", help="výstupní soubor uzlů (*_node.tntp)")
    ap.add_argument("--method", choices=["pivotmds-sm", "sparse-sgd"], required=True)
    ap.add_argument("--pivots", type=int, default=None, help="počet pivotů k (výchozí 200)")
    ap.add_argument("--mem-mb", type=float, default=None, help="paměťový limit v MB, podle něj se zvolí k")
    ap.add_argument("--seed", type=int, default=1, help="semínko generátoru náhodných čísel")
    ap.add_argument("--keep-zones", action="store_true", help="rozmístit i zóny (centroidy) s konektory")
    a = ap.parse_args(argv)
    pivots = a.pivots if (a.pivots or a.mem_mb) else VYCHOZI_PIVOTY

    warmup()
    ids, ei, ej, el = read_net(a.net)
    t0 = time.perf_counter()
    X, info = layout_network(ids, ei, ej, el, a.method, first_thru=read_first_thru(a.net),
                             keep_zones=a.keep_zones, pivots=pivots, mem_mb=a.mem_mb, seed=a.seed)
    t1 = time.perf_counter()
    write_node(a.node_out, ids, X)
    print(f"{a.method}: {ids.size} uzlů, {ei.size} hran, k = {info['k']}, iterací {info['iters']}, "
          f"{info['components']} komponent, {info['zones_dropped']} zón, čas {t1 - t0:.2f} s -> {a.node_out}")


if __name__ == "__main__":
    main()
