"""
Grade de comparação: genie x OLLA re-sintonizado x margem fixa x encolhimento.

Reproduz a tabela de 20 cenários (4 tempos de coerência x 5 atrasos de NTN)
e grava os resultados em res_shrink.json.

Restrição de validade: uma configuração só conta se o BLER medido for <= 13%.
'vazao' = -1 indica que nenhuma configuração da varredura respeitou o limite.

Uso:  python exp_shrink.py      (cerca de 7 minutos numa CPU comum)
"""
import json
import numpy as np
from la_sim import run

SLOTS, SEEDS, SLOT_MS, SIGMA = 80_000, [1, 2, 3], 0.5, 4.0
MARG = [0, 1, 2, 3, 4, 5, 6, 8, 10]
STEPS = [0.02, 0.05, 0.1, 0.2, 0.4]


def m(pol, **kw):
    rs = [run(pol, slots=SLOTS, seed=s, **kw) for s in SEEDS]
    return float(np.mean([r["vazao"] for r in rs])), float(np.mean([r["bler"] for r in rs]))


def best(pol, grid, param, **kw):
    bv, bp, bb = -1, None, None
    for g in grid:
        v, b = m(pol, **{param: g}, **kw)
        if b <= 0.13 and v > bv:
            bv, bp, bb = v, g, b
    return bv, bp, bb


CASES = [(2000., "VSAT fixo"), (300., "quase estatico"), (76., "pedestre"), (20., "urbano lento")]
DEL = [(26, "LEO600 regen"), (52, "LEO600 transp"), (84, "LEO1200"), (542, "GEO regen"), (1082, "GEO transp")]

print("=" * 84)
print(f"{'tau_c':<17}{'atraso':<16}{'genie':>7}{'OLLA*':>8}{'cego*':>8}{'shrink*':>9}{'melhor':>8}{'resid':>8}")
print("=" * 84)
out = {}
for tau, tn in CASES:
    for d, dn in DEL:
        g, _ = m("genie", tau_c_ms=tau, sigma_db=SIGMA, slot_ms=SLOT_MS)
        ov, ost, _ = best("olla", STEPS, "step_up", delay=d, tau_c_ms=tau, sigma_db=SIGMA, slot_ms=SLOT_MS)
        bv, bm, _ = best("blind", MARG, "margin_db", tau_c_ms=tau, sigma_db=SIGMA, slot_ms=SLOT_MS)
        sv, sm, _ = best("shrink", MARG, "margin_db", delay=d, tau_c_ms=tau, sigma_db=SIGMA, slot_ms=SLOT_MS)
        mx = max(ov, bv, sv)
        resid = 1 - mx / g
        vencedor = {ov: "OLLA*", bv: "cego*", sv: "shrink*"}[mx]
        out[f"{tn}|{dn}"] = {"tau_c_ms": tau, "atraso_slots": d, "atraso_ms": d * SLOT_MS,
                             "genie": g, "olla": ov, "olla_step": ost,
                             "cego": bv, "cego_margem": bm,
                             "shrink": sv, "shrink_margem": sm,
                             "resid": resid, "vencedor": vencedor}
        print(f"{tn:<17}{dn:<16}{g:>7.2f}{ov:>8.2f}{bv:>8.2f}{sv:>9.2f}  {vencedor:<7}{resid*100:>6.0f}%", flush=True)
    print("-" * 84, flush=True)

json.dump(out, open("res_shrink.json", "w"), indent=1, ensure_ascii=False)
print("gravado: res_shrink.json")
