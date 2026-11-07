"""Treina as referências e os modelos com as mesmas divisões e janelas."""
import argparse

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from preparar_dados import CONTEUDO, CONTADORES, PERFIL, PROCESSADOS, RAIZ, configuracao

SAIDA = RAIZ / "resultados" / "previsoes"
MODELOS = ["ultimo", "historico", "ridge", "lightgbm", "mlp", "lstm"]


def atributos(dados, dias, conjunto):
    bruto = dados[[f"{c}_{d}" for d in dias for c in CONTADORES]].to_numpy()
    bruto = bruto.reshape(-1, len(dias), len(CONTADORES))
    ganhos = np.diff(bruto[:, :, :2], axis=1, prepend=bruto[:, :1, :2])
    proporcao = bruto[:, :, 1:2] / np.maximum(bruto[:, :, :1], 1)
    seq = np.concatenate(
        [np.log1p(bruto), np.sign(ganhos) * np.log1p(np.abs(ganhos)), np.log1p(proporcao)],
        axis=2,
    )
    contexto = pd.DataFrame(index=dados.index)
    if conjunto != "trafego":
        contexto = np.log1p(dados[PERFIL].clip(lower=0))
    if conjunto == "conteudo":
        contexto = pd.concat([
            contexto, dados[CONTEUDO[1:]],
            pd.get_dummies(dados["topic"], prefix="tema", dummy_na=True, dtype=float),
        ], axis=1)
    return seq, contexto


class Rede(nn.Module):
    def __init__(self, tipo, passos, sinais, contexto):
        super().__init__()
        self.sequencia = nn.LSTM(sinais, 32, batch_first=True) if tipo == "lstm" else None
        largura = 32 if self.sequencia else passos * sinais
        self.saida = nn.Sequential(nn.Linear(largura + contexto, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, seq, contexto):
        if self.sequencia:
            seq = self.sequencia(seq)[0][:, -1]
        else:
            seq = seq.flatten(1)
        return self.saida(torch.cat([seq, contexto], dim=1)).squeeze(1)


def rede(tipo, seq, contexto, y, treino, validacao, teste, semente):
    torch.manual_seed(semente)
    seq = torch.tensor(seq, dtype=torch.float32)
    contexto = torch.tensor(contexto, dtype=torch.float32)
    alvo = torch.tensor(y, dtype=torch.float32)
    modelo = Rede(tipo, seq.shape[1], seq.shape[2], contexto.shape[1])
    otimizador = torch.optim.Adam(modelo.parameters(), lr=0.001)
    perda = nn.MSELoss()
    lotes = DataLoader(TensorDataset(seq[treino], contexto[treino], alvo[treino]),
                       batch_size=256, shuffle=True)
    melhor, espera = float("inf"), 0
    for _ in range(40):
        modelo.train()
        for x, c, z in lotes:
            otimizador.zero_grad()
            perda(modelo(x, c), z).backward()
            otimizador.step()
        modelo.eval()
        with torch.no_grad():
            erro = perda(modelo(seq[validacao], contexto[validacao]), alvo[validacao]).item()
        if erro < melhor:
            melhor, espera = erro, 0
            pesos = {nome: valor.detach().clone() for nome, valor in modelo.state_dict().items()}
        else:
            espera += 1
            if espera == 5:
                break
    if not np.isfinite(melhor):
        raise ValueError(f"Validação não finita para {tipo}.")
    modelo.load_state_dict(pesos)
    with torch.no_grad():
        return modelo(seq[teste], contexto[teste]).numpy()


def ganho_historico(ultimo, alvo, treino, teste):
    cortes = np.unique(np.quantile(ultimo[treino], np.linspace(0.1, 0.9, 9)))
    faixas = np.searchsorted(cortes, ultimo, side="right")
    ganho = np.maximum(alvo[treino] - ultimo[treino], 0)
    medianas = pd.Series(ganho).groupby(faixas[treino]).median()
    estimativa = medianas.reindex(faixas[teste]).fillna(np.median(ganho)).to_numpy()
    return ultimo[teste] + estimativa


def executar(dados, dias, conjunto, formulacao, modelos, semente):
    treino, validacao, teste = (dados["divisao"].eq(k).to_numpy()
                                for k in ("treino", "validacao", "teste"))
    alvo = dados["alvo"].to_numpy(dtype=float)
    ultimo = dados[f"play_count_{dias[-1]}"].to_numpy(dtype=float)
    seq, contexto = atributos(dados, dias, conjunto)
    if not contexto.empty:
        temas = [c for c in contexto if c.startswith("tema_") and not contexto.loc[treino, c].any()]
        contexto = contexto.drop(columns=temas)
        contexto = contexto.fillna(contexto.loc[treino].median()).fillna(0)
        contexto = StandardScaler().fit(contexto.loc[treino]).transform(contexto)
    else:
        contexto = np.empty((len(dados), 0))
    scaler = StandardScaler().fit(seq[treino].reshape(-1, seq.shape[2]))
    seq = scaler.transform(seq.reshape(-1, seq.shape[2])).reshape(seq.shape)
    tabular = np.concatenate([seq.reshape(len(dados), -1), contexto], axis=1)
    y = np.log1p(alvo if formulacao == "total" else np.maximum(alvo - ultimo, 0))
    for nome in modelos:
        if nome == "ultimo":
            previsto = ultimo[teste]
        elif nome == "historico":
            previsto = ganho_historico(ultimo, alvo, treino, teste)
        else:
            if nome in ("ridge", "lightgbm"):
                modelo = (Ridge(alpha=1) if nome == "ridge" else
                          LGBMRegressor(n_estimators=150, learning_rate=0.05,
                                        random_state=semente, verbosity=-1, n_jobs=2))
                modelo.fit(tabular[treino], y[treino])
                log_previsto = modelo.predict(tabular[teste])
            else:
                log_previsto = rede(nome, seq, contexto, y, treino, validacao, teste, semente)
            previsto = np.maximum(np.expm1(log_previsto), 0)
            if formulacao == "restante":
                previsto += ultimo[teste]
        colunas = ["video_id", "author_id", "create_date", "follower_count", "janela", "amostra", "alvo"]
        yield dados.loc[teste, colunas].assign(
            modelo=nome, atributos=conjunto, formulacao=formulacao,
            ultimo_observado=ultimo[teste], previsto=previsto,
        )


def treinar(amostra, modelos, conjuntos, formulacao, autores_novos=False):
    cfg = configuracao()
    janelas = pd.read_parquet(PROCESSADOS / "janelas.parquet")
    janelas = janelas[janelas["amostra"].eq(amostra)]
    if autores_novos:
        autores = sorted(janelas.loc[janelas["divisao"].eq("teste"), "author_id"].unique())
        rng = np.random.default_rng(cfg["semente"])
        reservados = rng.choice(autores, size=max(1, round(len(autores) * 0.2)), replace=False)
        janelas = janelas[janelas["divisao"].eq("teste") == janelas["author_id"].isin(reservados)]
    partes = []
    for tamanho, dados in janelas.groupby("janela"):
        if dados["divisao"].nunique() != 3:
            raise ValueError(f"Janela {tamanho} sem treino, validação ou teste após o filtro.")
        for conjunto in conjuntos:
            print(f"Janela {tamanho} | {conjunto} | {formulacao}", flush=True)
            partes.extend(executar(dados, cfg["janelas"][tamanho], conjunto,
                                   formulacao, modelos, cfg["semente"]))
    SAIDA.mkdir(parents=True, exist_ok=True)
    sufixo = "_autores_novos" if autores_novos else ""
    caminho = SAIDA / f"{amostra}_{formulacao}{sufixo}.parquet"
    pd.concat(partes, ignore_index=True).to_parquet(caminho, index=False)
    print(caminho)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amostra", choices=["comum", "por_janela"], default="comum")
    parser.add_argument("--modelos", nargs="+", choices=MODELOS, default=MODELOS)
    parser.add_argument("--atributos", nargs="+", choices=["trafego", "perfil", "conteudo"],
                        default=["trafego", "perfil", "conteudo"])
    parser.add_argument("--formulacao", choices=["total", "restante"], default="total")
    parser.add_argument("--autores-novos", action="store_true")
    args = parser.parse_args()
    treinar(args.amostra, args.modelos, args.atributos, args.formulacao, args.autores_novos)

