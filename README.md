# Previsão de visualizações no TikTok

Este projeto estima o total acumulado de visualizações no dia 30 a partir de 3, 5 ou 7 observações iniciais. A análise principal considera criadores com até 20 mil seguidores no dia da postagem.

## 1. Clonar e configurar no Windows

Você precisa do Git, do Python 3.9 de 64 bits e de acesso à internet para instalar os pacotes e baixar a base. Abra o PowerShell na pasta onde deseja salvar o projeto. Substitua `<URL_DO_REPOSITORIO>` pela URL de clonagem.

```powershell
git clone "<URL_DO_REPOSITORIO>" deepLearning
Set-Location -LiteralPath .\deepLearning
py -3.9 -m venv .venv

$python = '.\.venv\Scripts\python.exe'
& $python --version
& $python -m pip install -r requirements.txt
& $python -m pip check
```

Os comandos usam diretamente o Python da `.venv`. Se você abrir outro terminal, volte à raiz do projeto e defina `$python` novamente antes de continuar.

## 2. Preparar os dados

```powershell
& $python scripts\preparar_dados.py
& $python scripts\montar_janelas.py
```

O primeiro script baixa os três arquivos Parquet do Hugging Face em `dados/brutos/` e prepara as tabelas em `dados/processados/`. O segundo monta as janelas e salva `dados/processados/janelas.parquet`, com a amostra comum, as amostras por janela e a divisão cronológica entre treino, validação e teste.

Se quiser fixar uma revisão da base para reproduzir a coleta, copie o valor de `dados/processados/revisao_dataset.txt` para `revisao_dataset` em `configs/experimento.yaml`. O YAML também controla o limite de seguidores, as janelas e as datas de corte. Quando as datas estão em branco, o script escolhe os cortes a partir da amostra comum. Se uma divisão ficar vazia, ajuste os cortes para que haja tempo de observar o dia 30 dos vídeos usados em treino e validação.

## 3. Treinar e avaliar os modelos

Para verificar rapidamente o fluxo com as duas referências simples e Ridge:

```powershell
& $python scripts\treinar_modelos.py --modelos ultimo historico ridge --atributos trafego
& $python scripts\avaliar_previsoes.py resultados\previsoes\comum_total.parquet
```

Para rodar o experimento principal com as duas referências, Ridge, LightGBM, MLP e LSTM nas três janelas:

```powershell
& $python scripts\treinar_modelos.py
& $python scripts\avaliar_previsoes.py resultados\previsoes\comum_total.parquet
```

O treino principal grava no mesmo arquivo de previsões do teste rápido. Os CSVs de métricas e comparações correspondentes ficam em `resultados/metricas/`. Uma diferença negativa de MAE favorece o modelo ou a janela avaliada em relação à referência.

### Experimentos adicionais

Execute cada comando conforme a pergunta que quiser investigar:

```powershell
& $python scripts\treinar_modelos.py --amostra por_janela
& $python scripts\treinar_modelos.py --formulacao restante
& $python scripts\treinar_modelos.py --autores-novos
```

Esses comandos usam, respectivamente, todos os vídeos elegíveis para cada janela, estimam o ganho de visualizações que ainda falta até o dia 30 e avaliam autores reservados fora do treino e da validação. Para calcular as métricas, passe o caminho do Parquet exibido ao fim de cada treino para `scripts\avaliar_previsoes.py`.

## 4. Abrir os notebooks

Abra a pasta do projeto no VS Code com suporte a Jupyter. Em cada notebook, selecione o kernel que usa `.venv\Scripts\python.exe` e execute as células em ordem.

1. `notebooks/01_cobertura_e_qualidade.ipynb` mostra a cobertura por dia e o tamanho das amostras. Rode depois da preparação dos dados.
2. `notebooks/02_dinamica_das_visualizacoes.ipynb` analisa os ganhos diários, os picos, a desaceleração e a transição do dia 29 para o dia 30. Rode depois da preparação dos dados.
3. `notebooks/03_comparacao_das_previsoes.ipynb` compara os erros por modelo e janela. Rode depois do treinamento. Por padrão, ele lê `comum_total.parquet`; para visualizar outro experimento, ajuste a variável `arquivo` na primeira célula de código.

## 5. Retreinar com a divisão por criador

Use os arquivos `treino.parquet`, `validacao.parquet` e `teste.parquet` já preparados em `dados/divisao_por_criador/`. As proporções são definidas pelos criadores, com estratificação por faixa de seguidores. Esse cenário avalia criadores exclusivos entre conjuntos e não impõe corte cronológico. O script valida identificadores, sobreposição de autores, contadores e compatibilidade com o recorte do YAML antes do treino.

Na raiz do projeto, execute:

```powershell
.\.venv\Scripts\python.exe scripts\treinar_modelos.py --divisao criador
.\.venv\Scripts\python.exe scripts\avaliar_previsoes.py resultados\previsoes\criadores_comum_total.parquet
```

O treinamento usa as três janelas, os três conjuntos de atributos e os seis modelos existentes. O YAML deve corresponder à amostra já salva, incluindo o limite de 20 mil seguidores. As previsões ficam em `resultados/previsoes/criadores_comum_total.parquet`. Os CSVs recebem o prefixo `criadores_comum_total` em `resultados/metricas/`. Repetir esse cenário substitui seus próprios resultados. Para visualizar o cenário nos notebooks, atualize os caminhos das previsões e dos CSVs nas células correspondentes.
