"""Baixa e valida as tabelas do experimento."""
from pathlib import Path

import pandas as pd
import yaml
from huggingface_hub import hf_hub_download

RAIZ = Path(__file__).resolve().parents[1]
BRUTOS = RAIZ / "dados" / "brutos"
PROCESSADOS = RAIZ / "dados" / "processados"
CONTADORES = ["play_count", "like_count", "share_count"]
CONTEUDO = ["topic", "joy", "disgust", "sadness", "anger", "surprise", "fear"]
PERFIL = ["follower_count", "total_favorited"]


def configuracao():
    with (RAIZ / "configs" / "experimento.yaml").open(encoding="utf-8") as arquivo:
        return yaml.safe_load(arquivo)


def preparar():
    cfg = configuracao()
    BRUTOS.mkdir(parents=True, exist_ok=True)
    PROCESSADOS.mkdir(parents=True, exist_ok=True)
    tabelas = {}
    from huggingface_hub import HfApi
    revisao = HfApi().dataset_info(cfg["dataset"], revision=cfg["revisao_dataset"]).sha
    for nome, colunas in {
        "videos": ["video_id", "author_id", "create_date", *CONTEUDO],
        "engagement_daily": ["video_id", "date", "days_since_post", *CONTADORES],
        "creator_daily": ["author_id", "date", *PERFIL],
    }.items():
        caminho = hf_hub_download(
            cfg["dataset"], f"{nome}.parquet", repo_type="dataset",
            revision=revisao, local_dir=BRUTOS,
        )
        tabelas[nome] = pd.read_parquet(caminho, columns=colunas).drop_duplicates()
    videos, diario, autores = (tabelas[k] for k in ("videos", "engagement_daily", "creator_daily"))
    videos["create_date"] = pd.to_datetime(videos["create_date"]).dt.normalize()
    for tabela in (diario, autores):
        tabela["date"] = pd.to_datetime(tabela["date"]).dt.normalize()
    for tabela, chave in [(videos, ["video_id"]), (diario, ["video_id", "days_since_post"]),
                          (autores, ["author_id", "date"])]:
        if tabela[chave].isna().any().any() or tabela.duplicated(chave).any():
            raise ValueError(f"Chave nula ou duplicada após remover linhas idênticas: {chave}")
    videos = videos.merge(
        autores.rename(columns={"date": "create_date"}), on=["author_id", "create_date"],
        how="left", validate="many_to_one",
    )
    diario = diario[diario["days_since_post"].between(0, cfg["dia_alvo"])].copy()
    diario[CONTADORES] = diario[CONTADORES].where(diario[CONTADORES] >= 0)
    videos.to_parquet(PROCESSADOS / "videos.parquet", index=False)
    diario.to_parquet(PROCESSADOS / "diario.parquet", index=False)
    (PROCESSADOS / "revisao_dataset.txt").write_text(revisao + "\n", encoding="utf-8")
    print(f"{len(videos):,} vídeos e {len(diario):,} registros diários. Revisão: {revisao}")


if __name__ == "__main__":
    preparar()

