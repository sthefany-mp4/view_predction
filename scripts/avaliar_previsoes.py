"""Resume os erros e estima diferenças pareadas por reamostragem de criadores."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from preparar_dados import RAIZ, configuracao

SAIDA = RAIZ / "resultados" / "metricas"
CHAVES = ["janela", "modelo", "atributos", "formulacao"]


def metricas(dados):
    erro = dados["previsto"] - dados["alvo"]
    absoluto = erro.abs()
    return {
        "videos": len(dados), "criadores": dados["author_id"].nunique(),
        "mae": absoluto.mean(), "medae": absoluto.median(), "p90": absoluto.quantile(0.9),
        "r2": r2_score(dados["alvo"], dados["previsto"]) if len(dados) > 1 else np.nan,
        "vies": erro.mean(),
    }


def diferenca(referencia, candidato, rng, repeticoes):
    a = referencia.set_index("video_id")
    b = candidato.set_index("video_id")
    if not a.index.is_unique or not b.index.is_unique:
        raise ValueError("Cada previsão deve ter um único registro por vídeo no experimento.")
    if not a.index.sort_values().equals(b.index.sort_values()):
        return None
    erro_a = (a["previsto"] - a["alvo"]).abs()
    erro_b = (b["previsto"] - b["alvo"]).abs()
    por_autor = (erro_b - erro_a).groupby(a["author_id"]).agg(["sum", "size"]).to_numpy()
    if len(por_autor) < 2:
        return None
    valores = []
    for _ in range(repeticoes):
        amostra = por_autor[rng.integers(len(por_autor), size=len(por_autor))]
        valores.append(amostra[:, 0].sum() / amostra[:, 1].sum())
    return {"delta_mae": (erro_b - erro_a).mean(),
            "ic95_inf": np.quantile(valores, 0.025), "ic95_sup": np.quantile(valores, 0.975)}


def avaliar(caminho, repeticoes=1000):
    if repeticoes < 1:
        raise ValueError("Informe pelo menos uma repetição.")
    caminho = Path(caminho)
    dados = pd.read_parquet(caminho)
    grupos = dict(tuple(dados.groupby(CHAVES)))
    resumo, pares = [], []
    rng = np.random.default_rng(configuracao()["semente"])
    for chave, grupo in grupos.items():
        janela, modelo, atributos, formulacao = chave
        descricao = dict(zip(CHAVES, chave))
        resumo.append({**descricao, "grupo": "todos", **metricas(grupo)})
        limiar = grupo["alvo"].quantile(0.9)
        for nome, recorte in [("topo_10_pct", grupo[grupo["alvo"] >= limiar]),
                              ("abaixo_topo", grupo[grupo["alvo"] < limiar])]:
            if not recorte.empty:
                resumo.append({**descricao, "grupo": nome, **metricas(recorte)})
        referencias = []
        if modelo != "ultimo":
            referencias.append(("ultimo", (janela, "ultimo", atributos, formulacao)))
        if janela in (5, 7):
            referencias.append(("janela_anterior", (janela - 2, modelo, atributos, formulacao)))
        if atributos in ("perfil", "conteudo"):
            anterior = "trafego" if atributos == "perfil" else "perfil"
            referencias.append(("atributos_anteriores", (janela, modelo, anterior, formulacao)))
        if modelo in ("lightgbm", "mlp", "lstm"):
            anterior = "mlp" if modelo == "lstm" else "ridge"
            referencias.append((anterior, (janela, anterior, atributos, formulacao)))
        for nome, ref in referencias:
            if ref in grupos:
                comparacao = diferenca(grupos[ref], grupo, rng, repeticoes)
                if comparacao:
                    pares.append({**descricao, "referencia": nome, **comparacao})
    SAIDA.mkdir(parents=True, exist_ok=True)
    resumo = pd.DataFrame(resumo)
    pares = pd.DataFrame(pares, columns=[*CHAVES, "referencia", "delta_mae", "ic95_inf", "ic95_sup"])
    resumo.to_csv(SAIDA / f"{caminho.stem}_metricas.csv", index=False)
    pares.to_csv(SAIDA / f"{caminho.stem}_comparacoes.csv", index=False)
    return resumo, pares


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previsoes")
    parser.add_argument("--repeticoes", type=int, default=1000)
    args = parser.parse_args()
    resumo, _ = avaliar(args.previsoes, args.repeticoes)
    print(resumo[resumo["grupo"].eq("todos")].to_string(index=False))

