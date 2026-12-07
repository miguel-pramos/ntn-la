# ntn-la — adaptação de enlace do 5G NR sob CQI atrasado em NTN

Caracterização, por simulação, de quanto a adaptação de enlace usual do 5G NR
(CQI da TS 38.214 com correção por laço externo, OLLA) perde quando o CQI e o
ACK/NACK chegam com o atraso de enlaces de satélite, a partir de que atraso o laço deixa de respeitar o alvo de
BLER, e quanto uma predição linear clássica do canal recupera.

O OLLA não é especificado pelo 3GPP: as normas definem o relato de CQI e o
ACK/NACK, e a escolha do MCS no gNB fica a cargo do fabricante. O OLLA é o esquema
de referência na literatura [nakamura2002, pedersen2007].

Não propõe método novo: o preditor por encolhimento é predição linear clássica.
A contribuição é a medida.

## Reproduzir

Requer [uv](https://docs.astral.sh/uv/) e `make`. Python ≥ 3.11 é instalado pelo uv.

```sh
make grid    # roda a grade (CONFIG=exp/config/prototype.yaml) -> results/*.csv + .meta.json
make figs    # figuras e tabela de melhores do CSV mais recente -> figs/<nome>/
```

Outros alvos: `make help`, `make test` (rápidos), `make test-all` (inclui reprodução
do protótipo, minutos).

## Estrutura

| pasta | conteúdo |
|---|---|
| `sim/` | canal, MCS/BLER, CQI, políticas, laço por slot |
| `exp/` | configurações YAML, `run_grid.py`, `analysis.py` (IC 95%, regra de validade), `make_figures.py` |
| `results/` | CSVs brutos gerados por script, com `.meta.json` (commit, config, sementes). Nunca editados à mão. Fora do git |
| `figs/` | figuras geradas por `make figs`. Fora do git |
| `legacy/` | protótipo original (`la_sim.py`, `exp_shrink.py`), mantido como referência |
| `tests/` | pytest |

## Estado e limitações

Versão atual = protótipo portado: canal AR(1) na SNR em dB, CQI contínuo e ideal,
tabela de MCS e curvas de BLER aproximadas. O canal AR(1) é exatamente o modelo
para o qual o encolhimento é ótimo; nenhuma conclusão vale antes do simulador v2
(canal NTN da TR 38.811, CQI de 4 bits e MCS da TS 38.214).

## Licença

Código: MIT (`LICENSE`). Documentação: CC BY 4.0 (`LICENSE-docs`).
