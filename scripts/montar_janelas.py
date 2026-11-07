"""Monta amostras comparáveis com separação cronológica e maturação do alvo."""
import pandas as pd

from preparar_dados import CONTADORES, PROCESSADOS, configuracao


def carregar():
    return (pd.read_parquet(PROCESSADOS / "videos.parquet"),
            pd.read_parquet(PROCESSADOS / "diario.parquet"))


def dividir(dados, validacao=None, teste=None):
    datas = pd.Index(dados["create_date"].dropna().unique()).sort_values()
    if len(datas) < 3:
        raise ValueError("São necessárias pelo menos três datas de postagem.")
    validacao = pd.Timestamp(validacao) if validacao else datas[int(len(datas) * 0.45)]
    teste = pd.Timestamp(teste) if teste else datas[int(len(datas) * 0.80)]
    if validacao >= teste:
        raise ValueError("O início da validação deve anteceder o início do teste.")
    postagem, alvo = dados["create_date"], dados["data_alvo"]
    grupos = {
        "treino": dados[(postagem < validacao) & (alvo < validacao)],
        "validacao": dados[(postagem >= validacao) & (postagem < teste) & (alvo < teste)],
        "teste": dados[postagem >= teste],
    }
    if any(grupo.empty for grupo in grupos.values()):
        raise ValueError("Divisão vazia. Revise os cortes no YAML e reserve tempo para observar o dia 30.")
    return grupos


def montar():
    cfg = configuracao()
    videos, diario = carregar()
    videos = videos[videos["follower_count"].between(0, cfg["limite_seguidores"])]
    dias = sorted({dia for janela in cfg["janelas"].values() for dia in janela})
    inicial = diario[diario["days_since_post"].isin(dias)].pivot(
        index="video_id", columns="days_since_post", values=CONTADORES,
    ).reindex(columns=pd.MultiIndex.from_product([CONTADORES, dias]))
    inicial.columns = [f"{contador}_{dia}" for contador, dia in inicial.columns]
    alvo = diario.loc[diario["days_since_post"].eq(cfg["dia_alvo"]), ["video_id", "date", "play_count"]]
    alvo = alvo.rename(columns={"date": "data_alvo", "play_count": "alvo"}).dropna()
    base = videos.merge(alvo, on="video_id", validate="one_to_one").merge(
        inicial.reset_index(), on="video_id", validate="one_to_one",
    )
    base = base[base["data_alvo"] >= base["create_date"]]
    comum = base.dropna(subset=list(inicial.columns))
    cortes = pd.Index(comum["create_date"].unique()).sort_values()
    if len(cortes) < 5:
        raise ValueError("Poucas datas na amostra comum para definir os cortes.")
    validacao = cfg["inicio_validacao"] or cortes[int(len(cortes) * 0.45)]
    teste = cfg["inicio_teste"] or cortes[int(len(cortes) * 0.80)]
    partes = []
    for nome, janela in cfg["janelas"].items():
        colunas = [f"{contador}_{dia}" for contador in CONTADORES for dia in janela]
        for amostra, dados in [("comum", comum), ("por_janela", base.dropna(subset=colunas))]:
            grupos = dividir(dados, validacao, teste)
            partes.extend(grupo.assign(janela=int(nome), amostra=amostra, divisao=divisao)
                          for divisao, grupo in grupos.items())
    resultado = pd.concat(partes, ignore_index=True)
    resultado.to_parquet(PROCESSADOS / "janelas.parquet", index=False)
    print(f"Cortes: validação {validacao}, teste {teste}")
    print(resultado.groupby(["amostra", "janela", "divisao"]).size().to_string())


if __name__ == "__main__":
    montar()

