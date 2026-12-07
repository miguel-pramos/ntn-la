"""
Adaptação de enlace sob feedback atrasado — simulador mínimo (protótipo).

Objetivo: testar se o atraso de realimentação típico de NTN (13 a 541 ms)
degrada a adaptação de enlace, e sob quais condições de canal.

Modelo (proxy declarado, não é modelo de canal 3GPP NTN):
  - SNR(t) em dB = media + sigma * x(t), com x(t) processo AR(1) de
    correlação exp(-dt/tau_c). tau_c é o tempo de coerência.
  - O escalonador em t escolhe MCS a partir do CQI medido em t-d.
  - O ACK/NACK da transmissão em t chega em t+d; o OLLA só pode usá-lo aí.
  - BLER(gamma) logística em torno do limiar do MCS.

O ponto do experimento não é precisão absoluta: é a FORMA das curvas
em função de (atraso, tempo de coerência).

ATENÇÃO: o canal AR(1) é exatamente o modelo para o qual o estimador
por encolhimento ('shrink') é ótimo. Os resultados precisam ser refeitos
com modelo de canal de NTN realista antes de qualquer conclusão.
"""

import numpy as np

# ---- tabela de MCS simplificada (eficiência espectral, limiar SNR a 10% BLER)
SE = np.array([0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766, 1.6953,
               1.9141, 2.1602, 2.4063, 2.5703, 2.7305, 3.0293, 3.3223,
               3.6094, 3.9023, 4.2129, 4.5234, 4.8164, 5.1152, 5.3320, 5.5547])
SNR10 = np.array([-6.0, -4.5, -3.0, -1.5, 0.0, 1.5, 2.5, 3.5, 4.7, 5.9,
                  6.8, 7.6, 8.9, 10.2, 11.5, 12.8, 14.2, 15.6, 17.0,
                  18.5, 19.8, 21.5])
K_SLOPE = 1.5                       # inclinação da curva de BLER, por dB
SNR50 = SNR10 - np.log(9.0) / K_SLOPE   # ponto de 50% de BLER


def bler(gamma_db, mcs):
    return 1.0 / (1.0 + np.exp(K_SLOPE * (gamma_db - SNR50[mcs])))


def pick_mcs(snr_eff_db):
    """Maior MCS cujo limiar de 10% cabe no SNR efetivo estimado."""
    ok = np.nonzero(SNR10 <= snr_eff_db)[0]
    return int(ok[-1]) if ok.size else 0


def channel(slots, tau_c_ms, sigma_db, slot_ms, rng, mean_db=12.0):
    rho = np.exp(-slot_ms / max(tau_c_ms, 1e-9))
    x = np.empty(slots)
    x[0] = rng.standard_normal()
    innov = rng.standard_normal(slots) * np.sqrt(1 - rho ** 2)
    for t in range(1, slots):
        x[t] = rho * x[t - 1] + innov[t]
    return mean_db + sigma_db * x


def run(policy="olla", delay=0, tau_c_ms=76.0, sigma_db=4.0, slot_ms=0.5,
        slots=120_000, target_bler=0.10, step_up=0.1, ratio=None,
        margin_db=0.0, report_period=1, seed=0, warmup=10_000):
    """
    policy: 'genie'  -> usa o SNR verdadeiro do instante (limite superior)
            'fixed'  -> CQI atrasado + margem fixa, sem OLLA
            'blind'  -> ignora o CQI, usa a média de longo prazo menos margem
            'shrink' -> preditor linear ótimo para AR(1): encolhe o CQI
                        obsoleto na direção da média, pela correlação restante
            'olla'   -> CQI atrasado + OLLA com ACK/NACK também atrasado
    delay : atraso de realimentação, em slots (CQI e ACK)
    ratio : step_down/step_up. Se None, usa (1-alvo)/alvo (convergência ao alvo)
    """
    rng = np.random.default_rng(seed)
    snr = channel(slots, tau_c_ms, sigma_db, slot_ms, rng, )
    if ratio is None:
        ratio = (1.0 - target_bler) / target_bler
    step_down = step_up * ratio

    offset = 0.0
    pend = {}                       # slot de chegada do ACK -> sucesso?
    se_sum, n_tx, n_err = 0.0, 0, 0
    last_cqi = snr[0]

    for t in range(slots):
        # OLLA consome as confirmações que chegam agora
        if t in pend:
            for ok in pend.pop(t):
                offset += step_up if ok else -step_down
            offset = float(np.clip(offset, -12.0, 6.0))

        if policy == "genie":
            est = snr[t]
        elif policy == "shrink":
            # preditor linear otimo para AR(1): encolhe o CQI obsoleto
            # na direcao da media, na proporcao da correlacao restante
            src = max(t - delay, 0)
            if report_period > 1:
                src = (src // report_period) * report_period
            rho_d = np.exp(-(delay * slot_ms) / max(tau_c_ms, 1e-9))
            est = 12.0 + rho_d * (snr[src] - 12.0) - margin_db
        elif policy == "blind":
            # ignora o CQI obsoleto: usa a media de longo prazo menos margem
            est = 12.0 - margin_db
        else:
            src = max(t - delay, 0)
            if report_period > 1:
                src = (src // report_period) * report_period
            last_cqi = snr[src]
            est = last_cqi + (offset if policy == "olla" else -margin_db)

        m = pick_mcs(est)
        ok = rng.random() > bler(snr[t], m)     # sucesso contra o canal REAL

        if t >= warmup:
            n_tx += 1
            n_err += (not ok)
            se_sum += SE[m] if ok else 0.0

        if policy == "olla":
            pend.setdefault(t + max(delay, 1), []).append(ok)

    return {"vazao": se_sum / max(n_tx, 1),
            "bler": n_err / max(n_tx, 1),
            "n": n_tx}
