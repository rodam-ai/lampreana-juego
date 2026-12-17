#!/usr/bin/env python3
"""Tejados reales desde el LiDAR del PNOA para el juego de la Lampreana.

Para cada edificio del Catastro que ya trae el juego, toma los puntos LiDAR
clasificados como edificio (clase 6) que caen dentro de su planta y ajusta el
modelo de tejado que mejor los explica: plano, a un agua, a dos aguas o a cuatro
aguas. Guarda en cada edificio los planos del tejado y la línea de cumbrera; el
juego los usa en lugar de la estimación por la caja orientada.

Uso:
    pip install "laspy[lazrs]" numpy scipy
    python3 tools/lidar_tejados.py index.html teselas/*.laz            # sólo informe
    python3 tools/lidar_tejados.py index.html teselas/*.laz --escribir # guarda en index.html

Las teselas se descargan a mano (llevan reCAPTCHA) del Centro de Descargas del
CNIG: «LIDAR - 3ª Cobertura» (o 2ª), formato LAZ, buscando por municipio:
Villalba de la Lampreana, Villarrín de Campos y Villafáfila.

Coordenadas: el juego usa metros locales con x = este y z = sur. El script busca
solo el desplazamiento entre el juego y ETRS89 UTM 30N (EPSG:25830) cruzando las
plantas del Catastro con los puntos de edificio. Si ya lo conoces, pásalo con
--origen E N (coordenadas UTM del punto x = 0, z = 0 del juego).
"""
import argparse
import json
import math
import re
import sys

import numpy as np

try:
    import laspy
    from scipy.spatial import cKDTree
except ImportError:  # pragma: no cover
    sys.exit('Faltan dependencias: pip install "laspy[lazrs]" numpy scipy')


# ----------------------------------------------------------------------------
# Datos del juego
# ----------------------------------------------------------------------------
WORLD_RE = re.compile(r'(<script type="application/json" id="worlddata">)(.*?)(</script>)', re.S)


def leer_mundo(ruta):
    html = open(ruta, encoding='utf-8').read()
    m = WORLD_RE.search(html)
    if not m:
        sys.exit('No encuentro <script id="worlddata"> en ' + ruta)
    return html, m, json.loads(m.group(2))


def partes(data):
    out = []
    for p in data['parts']:
        if not isinstance(p, dict) or p.get('render', {}).get('round'):
            continue
        r = np.asarray(p['outer'], float)
        if len(r) < 3:
            continue
        out.append({'id': p['id'], 'r': r, 'holes': [np.asarray(h, float) for h in p.get('holes', [])], 'src': p})
    return out


# ----------------------------------------------------------------------------
# Geometría
# ----------------------------------------------------------------------------
def dentro(px, pz, ring):
    """Punto en polígono vectorizado (par-impar)."""
    x, z = ring[:, 0], ring[:, 1]
    x2, z2 = np.roll(x, -1), np.roll(z, -1)
    ins = np.zeros(len(px), bool)
    for a, b, c, d in zip(x, z, x2, z2):
        cruza = (b > pz) != (d > pz)
        with np.errstate(divide='ignore', invalid='ignore'):
            xi = (c - a) * (pz - b) / (d - b) + a
        ins ^= cruza & (px < xi)
    return ins


def dist_borde(px, pz, ring):
    best = np.full(len(px), np.inf)
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        ab = b - a
        L2 = ab @ ab or 1e-9
        t = np.clip(((px - a[0]) * ab[0] + (pz - a[1]) * ab[1]) / L2, 0, 1)
        best = np.minimum(best, np.hypot(px - (a[0] + t * ab[0]), pz - (a[1] + t * ab[1])))
    return best


# ----------------------------------------------------------------------------
# LiDAR
# ----------------------------------------------------------------------------
def leer_laz(rutas, clases):
    xs, ys, zs = [], [], []
    for ruta in rutas:
        las = laspy.read(ruta)
        cls = np.asarray(las.classification)
        sel = np.isin(cls, clases)
        print(f'  {ruta}: {len(cls):,} puntos, {sel.sum():,} de edificio')
        xs.append(np.asarray(las.x)[sel]); ys.append(np.asarray(las.y)[sel]); zs.append(np.asarray(las.z)[sel])
    if not xs or not sum(len(x) for x in xs):
        sys.exit('Ninguna tesela tiene puntos de las clases ' + str(clases))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)


def encajar(parts, E, N, res=4.0):
    """Desplazamiento (E0, N0) tal que E = E0 + x y N = N0 - z, por correlación de
    la máscara de plantas con la densidad de puntos de edificio."""
    e0, e1, n0, n1 = E.min(), E.max(), N.min(), N.max()
    W, H = int((e1 - e0) / res) + 1, int((n1 - n0) / res) + 1
    pts = np.zeros((H, W), np.float32)
    np.add.at(pts, (((n1 - N) / res).astype(int), ((E - e0) / res).astype(int)), 1)
    pts = np.minimum(pts, 4)
    # plantas del juego en una rejilla con el norte arriba (fila = z creciente = sur)
    allr = np.concatenate([p['r'] for p in parts])
    x0, z0 = allr[:, 0].min(), allr[:, 1].min()
    Wf, Hf = int((allr[:, 0].max() - x0) / res) + 1, int((allr[:, 1].max() - z0) / res) + 1
    if Wf * Hf > 60e6:
        sys.exit('El mundo es demasiado grande para el encaje automático: usa --origen E N')
    foot = np.zeros((Hf, Wf), np.float32)
    for p in parts:
        r = p['r']
        bx0, bz0 = r.min(0); bx1, bz1 = r.max(0)
        gx = np.arange(math.floor((bx0 - x0) / res), math.ceil((bx1 - x0) / res) + 1)
        gz = np.arange(math.floor((bz0 - z0) / res), math.ceil((bz1 - z0) / res) + 1)
        GX, GZ = np.meshgrid(gx, gz)
        ins = dentro(x0 + GX.ravel() * res, z0 + GZ.ravel() * res, r)
        foot[GZ.ravel()[ins].clip(0, Hf - 1), GX.ravel()[ins].clip(0, Wf - 1)] = 1
    foot -= foot.mean(); pts -= pts.mean()
    sh = (H + Hf, W + Wf)
    F = np.fft.rfft2(pts, sh) * np.conj(np.fft.rfft2(foot, sh))
    cc = np.fft.irfft2(F, sh)
    iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
    if iy > H: iy -= sh[0]
    if ix > W: ix -= sh[1]
    # fila 0 de foot (z = z0) cae en la fila iy de pts (N = n1 - iy*res); columna 0 (x = x0) en E = e0 + ix*res
    E0 = e0 + ix * res - x0
    N0 = n1 - iy * res + z0
    return refinar(parts, E, N, E0, N0)


def refinar(parts, E, N, E0, N0, paso=0.25, radio=6.0):
    tree = cKDTree(np.c_[E, N])
    muestra = parts[:: max(1, len(parts) // 400)]
    best = (-1, E0, N0)
    for de in np.arange(-radio, radio + 1e-6, paso * 4):
        for dn in np.arange(-radio, radio + 1e-6, paso * 4):
            s = puntuar(muestra, tree, E, N, E0 + de, N0 + dn)
            if s > best[0]: best = (s, E0 + de, N0 + dn)
    _, E0, N0 = best
    for de in np.arange(-paso * 4, paso * 4 + 1e-6, paso):
        for dn in np.arange(-paso * 4, paso * 4 + 1e-6, paso):
            s = puntuar(muestra, tree, E, N, E0 + de, N0 + dn)
            if s > best[0]: best = (s, E0 + de, N0 + dn)
    return best[1], best[2]


def puntuar(parts, tree, E, N, E0, N0):
    total = 0
    for p in parts:
        r = p['r']
        c = r.mean(0)
        rad = np.hypot(*(r - c).T).max()
        idx = tree.query_ball_point([E0 + c[0], N0 - c[1]], rad)
        if idx:
            idx = np.asarray(idx)
            total += dentro(E[idx] - E0, N0 - N[idx], r).sum()
    return total


# ----------------------------------------------------------------------------
# Ajuste de tejados
# ----------------------------------------------------------------------------
def ls(cols, y):
    A = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef, float(((A @ coef - y) ** 2).sum())


def ajustar(x, z, y, ring):
    n = len(y)
    c = ring.mean(0)
    X, Z = x - c[0], z - c[1]
    one = np.ones(n)
    res = {}
    (a,), rss = ls([one], y)
    res['flat'] = dict(rss=rss, k=1, planes=[[0.0, 0.0, a]])
    coef, rss = ls([X, Z, one], y)
    res['shed'] = dict(rss=rss, k=3, planes=[[coef[0], coef[1], coef[2] - coef[0] * c[0] - coef[1] * c[1]]])
    best = None
    for paso, rango in ((4, np.arange(0, 180, 4)), (1, None)):
        thetas = rango if rango is not None else np.arange(best['th'] - 4, best['th'] + 4.01, 1)
        for th in thetas:
            t = math.radians(th)
            ux, uz = math.cos(t), math.sin(t)
            d = -X * uz + Z * ux
            dr = np.ptp(d) or 1
            for off in np.linspace(d.min() + .15 * dr, d.max() - .15 * dr, 15):
                coef, rss = ls([one, -np.abs(d - off)], y)
                if coef[1] > 0 and (best is None or rss < best['rss']):
                    best = dict(rss=rss, th=th, off=off, a=coef[0], kk=coef[1])
    if best:
        t = math.radians(best['th']); ux, uz = math.cos(t), math.sin(t); nx, nz = -uz, ux
        ox, oz = c[0] + nx * best['off'], c[1] + nz * best['off']
        a, k = best['a'], best['kk']
        no = nx * ox + nz * oz
        res['gable'] = dict(rss=best['rss'], k=4, planes=[[-k * nx, -k * nz, a + k * no], [k * nx, k * nz, a - k * no]],
                            ax=(ux, uz), o=(ox, oz), a=a, kk=k)
        # cuatro aguas: misma pendiente en los testeros
        u = (x - ox) * ux + (z - oz) * uz
        d = (x - ox) * nx + (z - oz) * nz
        ur = np.ptp(u) or 1
        hb = None
        for uc in np.linspace(u.min() + .3 * ur, u.max() - .3 * ur, 7):
            for hl in np.linspace(0, .45 * ur, 10):
                coef, rss = ls([one, -np.maximum(np.abs(d), np.abs(u - uc) - hl)], y)
                if coef[1] > 0 and (hb is None or rss < hb['rss']):
                    hb = dict(rss=rss, uc=uc, hl=hl, a=coef[0], kk=coef[1])
        if hb:
            a, k, uc, hl = hb['a'], hb['kk'], hb['uc'], hb['hl']
            uo = ux * ox + uz * oz
            planes = [[-k * nx, -k * nz, a + k * no], [k * nx, k * nz, a - k * no],
                      [-k * ux, -k * uz, a + k * (uo + uc + hl)], [k * ux, k * uz, a - k * (uo + uc - hl)]]
            res['hip'] = dict(rss=hb['rss'], k=6, planes=planes, ax=(ux, uz), o=(ox + ux * uc, oz + uz * uc), a=a, kk=k, hl=hl)
    # criterio de información bayesiano con un suelo de ruido de 5 cm
    def bic(m):
        return n * math.log(max(m['rss'] / n, 0.05 ** 2)) + m['k'] * math.log(n)
    tipo = min(res, key=lambda t: bic(res[t]))
    m = res[tipo]
    if tipo in ('gable', 'hip') and m['kk'] < .08:
        tipo, m = 'flat', res['flat']
    if tipo == 'shed' and math.hypot(m['planes'][0][0], m['planes'][0][1]) < .05:
        tipo, m = 'flat', res['flat']
    return tipo, m, math.sqrt(m['rss'] / n)


def tejado(p, x, z, y):
    ring = p['r']
    # fuera los bordes (aleros, canalones, fachadas) y lo que sobresale (chimeneas, antenas, árboles)
    keep = dist_borde(x, z, ring) > .45
    if keep.sum() < 12:
        return None
    x, z, y = x[keep], z[keep], y[keep]
    for _ in range(2):
        tipo, m, rms = ajustar(x, z, y, ring)
        pred = np.min([P[0] * x + P[1] * z + P[2] for P in m['planes']], axis=0)
        r = y - pred
        mad = np.median(np.abs(r - np.median(r))) * 1.4826 + .05
        ok = np.abs(r) < 3 * mad
        if ok.all() or ok.sum() < 12:
            break
        x, z, y = x[ok], z[ok], y[ok]
    out = {'t': tipo, 'pl': [[round(float(v), 4) for v in P] for P in m['planes']], 'rms': round(rms, 3), 'n': int(len(y))}
    if tipo in ('gable', 'hip'):
        ux, uz = m['ax']; ox, oz = m['o']
        if tipo == 'hip':
            hl = m['hl']
        else:  # la cumbrera abarca la planta
            u = (ring[:, 0] - ox) * ux + (ring[:, 1] - oz) * uz
            ox, oz = ox + ux * (u.max() + u.min()) / 2, oz + uz * (u.max() + u.min()) / 2
            hl = (u.max() - u.min()) / 2
        out['rg'] = [[round(ox - ux * hl, 3), round(oz - uz * hl, 3)], [round(ox + ux * hl, 3), round(oz + uz * hl, 3)], round(float(m['a']), 3)]
    return out


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('html')
    ap.add_argument('laz', nargs='+')
    ap.add_argument('--origen', nargs=2, type=float, metavar=('E', 'N'))
    ap.add_argument('--clases', default='6', help='clases LAS de edificio, separadas por comas (6)')
    ap.add_argument('--rms-max', type=float, default=.6, help='descarta ajustes con más error (m)')
    ap.add_argument('--escribir', action='store_true', help='guardar los tejados en el HTML')
    a = ap.parse_args()

    html, m, data = leer_mundo(a.html)
    parts = partes(data)
    hmin = data['hmin']
    print(f'{len(parts)} edificios en el juego; altitud base {hmin:.2f} m')
    print('Leyendo LiDAR…')
    E, N, Zabs = leer_laz(a.laz, [int(c) for c in a.clases.split(',')])
    if a.origen:
        E0, N0 = a.origen
    else:
        print('Buscando el encaje entre el juego y UTM 30N…')
        E0, N0 = encajar(parts, E, N)
    x, z, y = E - E0, N0 - N, Zabs - hmin
    print(f'Origen del juego en UTM 30N: E={E0:.2f} N={N0:.2f}')

    tree = cKDTree(np.c_[x, z])
    cuenta, total, dentro_total = {}, 0, 0
    for p in parts:
        r = p['r']
        c = r.mean(0)
        idx = tree.query_ball_point(c, np.hypot(*(r - c).T).max())
        p['src']['render'].pop('lidar', None)
        if len(idx) < 12:
            continue
        idx = np.asarray(idx)
        ins = dentro(x[idx], z[idx], r)
        for h in p['holes']:
            ins &= ~dentro(x[idx], z[idx], h)
        idx = idx[ins]
        dentro_total += len(idx)
        t = tejado(p, x[idx], z[idx], y[idx]) if len(idx) >= 12 else None
        if not t or t['rms'] > a.rms_max:
            continue
        total += 1
        cuenta[t['t']] = cuenta.get(t['t'], 0) + 1
        p['src']['render']['lidar'] = t
    frac = dentro_total / max(1, len(x))
    print(f'{frac:.0%} de los puntos de edificio caen en plantas del Catastro')
    if frac < .3:
        print('AVISO: encaje dudoso. Comprueba las teselas o pasa --origen E N.')
    print(f'Tejados ajustados: {total} de {len(parts)}  ' + ', '.join(f'{k}: {v}' for k, v in sorted(cuenta.items())))
    if a.escribir:
        data.setdefault('lidar', {})['origen'] = [round(E0, 3), round(N0, 3)]
        nuevo = html[:m.start(2)] + json.dumps(data, separators=(',', ':')) + html[m.end(2):]
        open(a.html, 'w', encoding='utf-8').write(nuevo)
        print('Guardado en', a.html)


if __name__ == '__main__':
    main()
