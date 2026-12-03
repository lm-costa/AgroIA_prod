"""
Modelo de produtividade de soja de Gomes et al. (2014, Ciencia Rural 44(1):43-48), adaptado ao
Parana com balanco hidrico simples (o artigo usa a equacao de Richards com solo medido).

Diario, da emergencia ate a maturacao (DAE = 0 .. L-1):
  qp = [eta*bo + (1-eta)*bc] * alfa * beta * lambda * IAF/5        (kg/ha/dia)
  eta  = (Ac - 0.5*Rg)/(0.8*Ac) = 1.25 - 0.625*Rg/Ac, limitado a [0,1]  (fracao de ceu nublado)
  alfa = 1 - (Tm - 20)/(35 - 20), limitado a [0,1]; beta = 0.92; lambda = 0.30
  IAF  = a*exp(-0.5*((DAE-b)/c)^2)
  W    = A*TR/De                                  (TR em mm/dia, De = deficit de vapor em hPa)
  qR   = qp/2 + W/2 - 0.5*sqrt((qp+W)^2 - 4*(1-eps)*qp*W)         (hiperbole nao retangular)
  QR   = soma(qR);  graos = IC*QR  (o artigo: Pgc = 1.15*QR*IC a 13% de umidade; aqui o alvo e
                                    materia seca, entao o fator 1.15 e a umidade se cancelam)

Ac, bc, bo: Tabela 3 de Doorenbos & Kassam (FAO 33) reproduzida em Kassam (1977) / estudo de
Mocambique (https://edepot.wur.nl/479768), para 10, 20 e 30 S, interpolada por latitude e dia do ano.
Ac e Rg em cal/cm2/dia; bc e bo em kg/ha/dia (cultura com IAF 5).

PREMISSAS minhas (nao estao no artigo): balanco hidrico em balde unico (TAW, p=0.5, drenagem do
excesso, sem escoamento), TR potencial = 1.1*ETo*(1-exp(-0.5*IAF)), evaporacao do solo
= 0.5*ETo*exp(-0.5*IAF)*S/TAW, ETo de Penman-Monteith (FAO-56).
"""
import numpy as np

# Tabela 3 (colunas Jan..Dez, reordenadas de Jul..Jun do original).
_JUL_JUN = {
    10: {'Ac': [299, 332, 359, 375, 377, 374, 375, 377, 369, 345, 311, 291],
         'bc': [376, 401, 422, 437, 440, 440, 440, 439, 431, 411, 385, 370],
         'bo': [197, 212, 225, 234, 236, 235, 236, 235, 230, 218, 203, 193]},
    20: {'Ac': [249, 293, 337, 375, 394, 400, 399, 386, 357, 313, 264, 238],
         'bc': [334, 371, 407, 439, 460, 468, 465, 451, 425, 387, 348, 325],
         'bo': [170, 193, 215, 235, 246, 250, 249, 242, 226, 203, 178, 164]},
    30: {'Ac': [191, 245, 303, 363, 400, 417, 411, 384, 333, 270, 210, 179],
         'bc': [281, 333, 385, 437, 471, 489, 483, 456, 412, 356, 299, 269],
         'bo': [137, 168, 200, 232, 251, 261, 258, 243, 216, 182, 148, 130]},
}
TABLE3 = {lat: {k: np.roll(np.array(v, float), 6) for k, v in d.items()} for lat, d in _JUL_JUN.items()}
_MID_DOY = np.array([15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5])

LAMBDA, BETA = 0.30, 0.92
T_LI, T_LS = 20.0, 35.0
EMERGENCE_DAYS = 7           # semeadura -> emergencia (premissa)
SOWING_OFFSET = 61           # 1 set -> 1 nov (dias de pre-semeadura simulados no balanco hidrico)

# nome: (padrao, min, max). 'strict' calibra so os tres primeiros; o resto fica no padrao.
PARAMS = {'A': (42.5, 5.0, 150.0), 'eps': (0.01, 0.001, 0.3), 'IC': (0.30, 0.10, 0.60),
          'a': (5.0, 2.0, 8.0), 'b': (65.0, 40.0, 100.0), 'c': (30.0, 10.0, 50.0), 'TAW': (100.0, 40.0, 200.0)}
STRICT = ('A', 'eps', 'IC')
EXTENDED = tuple(PARAMS)
CYCLE_DAYS = 120             # DAE ate a maturacao (premissa)


def table3_daily(lat, doy):
    """Ac, bc, bo para a latitude (graus, sul negativo) e dias do ano `doy` (array)."""
    la = float(np.clip(abs(lat), 10, 30))
    lo, hi = (10, 20) if la <= 20 else (20, 30)
    w = (la - lo) / 10.0
    out = {}
    for k in ('Ac', 'bc', 'bo'):
        monthly = (1 - w) * TABLE3[lo][k] + w * TABLE3[hi][k]
        out[k] = np.interp(doy, _MID_DOY, monthly, period=365)
    return out


def _e_sat(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))  # kPa


def eto_penman_monteith(tmin, tmax, vap_hpa, irrad_j, wind, lat, elev, doy):
    """ETo FAO-56 (mm/dia). irrad em J/m2/dia, vap em hPa, vento a 2 m."""
    rs = irrad_j / 1e6
    tm = (tmin + tmax) / 2
    es = (_e_sat(tmin) + _e_sat(tmax)) / 2
    ea = np.minimum(vap_hpa / 10.0, es)
    phi = np.radians(lat)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    dec = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    ra = (24 * 60 / np.pi) * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))
    rso = (0.75 + 2e-5 * elev) * ra
    rnl = 4.903e-9 * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2 * (0.34 - 0.14 * np.sqrt(ea)) \
        * (1.35 * np.clip(rs / rso, 0.3, 1.0) - 0.35)
    rn = 0.77 * rs - rnl
    delta = 4098 * _e_sat(tm) / (tm + 237.3) ** 2
    gamma = 0.665e-3 * 101.3 * ((293 - 0.0065 * elev) / 293) ** 5.26
    et = (0.408 * delta * rn + gamma * 900 / (tm + 273) * wind * (es - ea)) / (delta + gamma * (1 + 0.34 * wind))
    return np.maximum(et, 0.0)


def build_sample(weather, lat, elev, doy0_date, n_days=None):
    """
    Entradas diarias (arrays de comprimento T) de uma safra, a partir de 1 set (SOWING_OFFSET dias
    antes da semeadura em 1 nov). `weather`: DataFrame com IRRAD, TMIN, TMAX, T2M, VAP, RAIN, WIND
    ja recortado de 1 set ate 1 set + T dias.
    """
    import pandas as pd
    d = pd.to_datetime(weather['date'])
    doy = d.dt.dayofyear.values
    irrad, tmin, tmax = weather['IRRAD'].values, weather['TMIN'].values, weather['TMAX'].values
    vap, wind = weather['VAP'].values, weather['WIND'].values
    t = table3_daily(lat, doy)
    tm = (tmin + tmax) / 2
    es_hpa = (_e_sat(tmin) + _e_sat(tmax)) / 2 * 10
    return {
        'Ac': t['Ac'], 'bc': t['bc'], 'bo': t['bo'],
        'Rg': irrad / 1e6 * 23.9,                       # MJ/m2 -> cal/cm2/dia
        'Tm': tm, 'De': np.maximum(es_hpa - vap, 2.0),  # hPa, piso para evitar W -> infinito
        'rain': weather['RAIN'].values * 10.0,          # cm -> mm
        'eto': eto_penman_monteith(tmin, tmax, vap, irrad, wind, lat, elev, doy),
    }


_KEYS = ('Ac', 'bc', 'bo', 'Rg', 'Tm', 'De', 'rain', 'eto')


def stack_samples(samples):
    """Empilha as entradas diarias (n amostras x T dias). Fazer uma vez por calibracao e passar a simulate()."""
    return {k: np.stack([s[k] for s in samples]) for k in _KEYS}


def simulate(samples, params):
    """
    samples: lista de dicts de build_sample (mesmo comprimento T) ou o resultado de stack_samples.
    params: dict com os 7 nomes. Retorna array com QR (kg/ha de materia seca da parte aerea) por amostra.
    """
    p = {k: v[0] for k, v in PARAMS.items()}
    p.update(params)
    st = samples if isinstance(samples, dict) else stack_samples(samples)
    Ac, bc, bo, Rg, Tm, De, rain, eto = (st[k] for k in _KEYS)
    n, T = Ac.shape
    eta = np.clip((Ac - 0.5 * Rg) / (0.8 * Ac), 0.0, 1.0)
    alfa = np.clip(1 - (Tm - T_LI) / (T_LS - T_LI), 0.0, 1.0)
    taw = p['TAW']
    S = np.full(n, 0.5 * taw)
    e0 = SOWING_OFFSET + EMERGENCE_DAYS
    QR = np.zeros(n)
    for t in range(T):
        dae = t - e0
        active = 0 <= dae < CYCLE_DAYS
        iaf = p['a'] * np.exp(-0.5 * ((dae - p['b']) / p['c']) ** 2) if active else 0.0
        S = np.minimum(S + rain[:, t], taw)
        es_ = 0.5 * eto[:, t] * np.exp(-0.5 * iaf) * S / taw
        tr_pot = 1.1 * eto[:, t] * (1 - np.exp(-0.5 * iaf))
        ks = np.clip(S / (0.5 * taw), 0.0, 1.0)
        tr = np.minimum(ks * tr_pot, np.maximum(S - es_, 0.0))
        S = np.maximum(S - es_ - tr, 0.0)
        if active:
            qp = (eta[:, t] * bo[:, t] + (1 - eta[:, t]) * bc[:, t]) * alfa[:, t] * BETA * LAMBDA * iaf / 5.0
            w = p['A'] * tr / De[:, t]
            disc = np.maximum((qp + w) ** 2 - 4 * (1 - p['eps']) * qp * w, 0.0)
            QR += qp / 2 + w / 2 - 0.5 * np.sqrt(disc)
    return QR


def grain_yield(QR, params):
    """Graos em materia seca (kg/ha) = IC*QR."""
    return QR * params.get('IC', PARAMS['IC'][0])
