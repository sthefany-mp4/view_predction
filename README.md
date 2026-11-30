
# View Growth Dynamics and Early Popularity Prediction of TikTok Videos

This repository contains the source code and experimental notebooks associated with the study **View Growth Dynamics and Early Popularity Prediction of TikTok Videos**, developed within the Postgraduate Program in Electrical Engineering (PPGEEL) at the State University of Amazonas (UEA), Brazil.

## Authors

- Sthefany do Socorro Souza da Silva
- Kaio Alexandre Silva Lima
- Tiago Eugenio de Melo

## 1. Overview

This study investigates the temporal dynamics of TikTok video popularity and predicts cumulative views on day 30 using three, five, or seven daily observations. The analysis focuses on videos posted by creators with at most 20,000 followers.

The experimental evaluation includes:

- Daily view growth, observed peaks, and sustained deceleration.
- Three observation windows: days 0–2, 0–4, and 0–6.
- Three feature sets combining traffic, creator profile, and content attributes.
- Two baselines and four trained models.
- Creator-disjoint training, validation, and test sets.
- Paired statistical comparisons using creator-level bootstrap.
- Sensitivity analysis of high-view-count videos.

## 2. Dataset

The experiments use the [TikTok Creator and Video Engagement (200K)](https://huggingface.co/datasets/lingbow/tiktok-video-engagement-200k) dataset, available on Hugging Face under the Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) license.

| Dataset characteristic | Value |
|---|---:|
| Total videos | 209,543 |
| Total creators | 1,872 |
| Videos from creators with at most 20,000 followers | 124,894 |
| Videos with complete day 1–30 view records | 22,503 |
| Eligible trajectories for peak analysis | 22,336 |
| Common prediction sample | 19,701 |

The dataset revision used in the study is:

`ef0da889e05dea58754bc0ce2d0e2ed6b697fdf2`

The original dataset files are downloaded during data preparation.

## 3. Repository Structure

```text
.
├── configs/
│   └── experimento.yaml
├── dados/
│   ├── brutos/
│   ├── processados/
│   └── divisao_por_criador/
├── notebooks/
│   ├── 01_cobertura_e_qualidade.ipynb
│   ├── 02_dinamica_das_visualizacoes.ipynb
│   ├── 03_comparacao_das_previsoes.ipynb
│   ├── 04_divisao_por_criador.ipynb
│   └── 05_sensibilidade_videos_extremos.ipynb
├── resultados/
│   ├── previsoes/
│   ├── metricas/
│   └── sensibilidade_criadores/
├── scripts/
│   ├── preparar_dados.py
│   ├── montar_janelas.py
│   ├── treinar_modelos.py
│   └── avaliar_previsoes.py
├── .gitignore
├── requirements.txt
└── README.md
```

- `configs/`: experimental configuration.
- `dados/`: raw data, processed data, and experimental splits.
- `notebooks/`: exploratory analysis and experimental evaluation.
- `resultados/`: predictions, evaluation metrics, and sensitivity analysis.
- `scripts/`: data preparation, model training, and evaluation.

Some data and result directories are populated during execution.

## 4. Computational Environment

The experiments were conducted using the following environment:

| Component | Specification |
|---|---|
| Operating system | Windows 11 (64-bit) |
| Processor | Intel Core i5-13420H |
| CPU cores / threads | 8 / 12 |
| RAM | Approximately 16 GB |
| Python | 3.9.13 (64-bit) |
| pandas | 2.2.3 |
| NumPy | 1.26.4 |
| PyArrow | 19.0.1 |
| huggingface_hub | 0.29.3 |
| scikit-learn | 1.6.1 |
| LightGBM | 4.6.0 |
| PyTorch | 2.6.0 |
| SciPy | 1.13.1 |
| Matplotlib | 3.9.4 |
| seaborn | 0.13.2 |
| PyYAML | 6.0.2 |
| ipykernel | 6.29.5 |

Neural networks were trained on CPU without CUDA acceleration. LightGBM used two processing threads.

The reported training time was less than ten minutes. This value represents an approximate reported duration rather than a controlled per-model runtime measurement.

## 5. Installation

The following instructions are intended for Windows using PowerShell.

Git, Python 3.9 (64-bit), and internet access are required.

Clone the repository and create a virtual environment:

```powershell
git clone "<REPOSITORY_URL>" deepLearning
Set-Location -LiteralPath .\deepLearning
py -3.9 -m venv .venv

$python = '.\.venv\Scripts\python.exe'
& $python --version
& $python -m pip install -r requirements.txt
& $python -m pip check
```

Replace `<REPOSITORY_URL>` with the repository cloning URL.

The commands use the Python executable directly from the virtual environment. When opening a new terminal, return to the repository root and redefine `$python` before continuing.

## 6. Data Preparation

Before running the experiments, verify that `configs/experimento.yaml` specifies the dataset revision used in the article and the follower-count threshold of 20,000.

The dataset revision should be configured as follows:

```yaml
revisao_dataset: "ef0da889e05dea58754bc0ce2d0e2ed6b697fdf2"
```

Run the data preparation scripts:

```powershell
& $python scripts\preparar_dados.py
& $python scripts\montar_janelas.py
```

The first script downloads the following Parquet files from Hugging Face:

- `videos.parquet`
- `engagement_daily.parquet`
- `creator_daily.parquet`

Raw data are stored in `dados/brutos/`, while processed data are stored in `dados/processados/`.

The second script constructs the observation windows and saves `dados/processados/janelas.parquet`, including the common sample, window-specific samples, and chronological experimental splits.

The dataset revision used during preparation is recorded in `dados/processados/revisao_dataset.txt`.

## 7. Main Experiment: Creator-Disjoint Evaluation

The results reported in the article were obtained using a creator-disjoint evaluation protocol.

Creators were stratified into ten follower-count ranges and assigned to training, validation, and test sets in approximate proportions of 70%, 20%, and 10%, respectively, using a random seed of 42.

| Set | Creators | Videos |
|---|---:|---:|
| Training | 828 | 13,965 |
| Validation | 238 | 3,998 |
| Test | 117 | 1,738 |
| **Total** | **1,183** | **19,701** |

No creator appears in more than one experimental set. Publication periods may overlap across sets.

### 7.1. Creator-Based Split

After data preparation, execute:

`notebooks/04_divisao_por_criador.ipynb`

The creator-disjoint experiment requires the following files:

```text
dados/divisao_por_criador/treino.parquet
dados/divisao_por_criador/validacao.parquet
dados/divisao_por_criador/teste.parquet
```

Before training, ensure that these files are available and that the experimental configuration matches the prepared sample, including the follower-count threshold of 20,000.

### 7.2. Model Training and Evaluation

Run the main experiment:

```powershell
& $python scripts\treinar_modelos.py --divisao criador
& $python scripts\avaliar_previsoes.py resultados\previsoes\criadores_comum_total.parquet
```

The training script validates identifiers, creator overlap, engagement counts, and compatibility with the experimental configuration.

Predictions are saved to:

`resultados/previsoes/criadores_comum_total.parquet`

Evaluation metrics and paired comparisons are saved in `resultados/metricas/` using the prefix `criadores_comum_total`.

Repeating the experiment replaces its previously generated results.

### 7.3. Observation Windows

| Observations | Input period | Prediction target |
|---:|---|---|
| 3 | Days 0–2 | Day-30 cumulative views |
| 5 | Days 0–4 | Day-30 cumulative views |
| 7 | Days 0–6 | Day-30 cumulative views |

### 7.4. Feature Sets

| Feature set | Attributes |
|---|---|
| T | Cumulative views, likes, shares, daily changes in views and likes, and likes-to-views ratio |
| T + P | Traffic features, follower count, and total account likes |
| T + P + C | Traffic and profile features, topic labels, and six emotion scores |

### 7.5. Prediction Models

The evaluated approaches are:

- Last-observation baseline
- Historical-gain baseline
- Ridge regression
- LightGBM
- Multilayer Perceptron (MLP)
- Long Short-Term Memory (LSTM)

### 7.6. Evaluation Metrics

Model performance is evaluated using:

- Mean Absolute Error (MAE)
- Median Absolute Error (MedAE)
- 90th percentile of absolute error (P90)
- Coefficient of determination (R²)
- Mean signed prediction error (Bias)

Paired comparisons use 1,000 creator-level bootstrap replicates with seed 42 and 95% confidence intervals. Negative MAE differences favor the candidate configuration.

## 8. Experimental Notebooks

Open the repository in VS Code with Jupyter support. Select the Python kernel associated with `.venv\Scripts\python.exe` and execute the notebook cells in order.

| Notebook | Purpose |
|---|---|
| `01_cobertura_e_qualidade.ipynb` | Dataset coverage, data quality, and analytical samples |
| `02_dinamica_das_visualizacoes.ipynb` | Daily view growth, observed peaks, and sustained deceleration |
| `03_comparacao_das_previsoes.ipynb` | Prediction performance, feature comparisons, and paired statistical analysis |
| `04_divisao_por_criador.ipynb` | Stratified creator-disjoint experimental split |
| `05_sensibilidade_videos_extremos.ipynb` | Sensitivity analysis of high-view-count videos |

### Execution Order

To reproduce the main experiment reported in the article:

1. Run the data preparation scripts described in Section 6.
2. Execute notebook 01 to inspect dataset coverage and quality.
3. Execute notebook 04 to prepare the creator-disjoint split.
4. Execute notebook 02 to analyze view growth dynamics.
5. Train and evaluate the models using the creator-disjoint protocol described in Section 7.
6. Execute notebook 03 to compare prediction performance.
7. Execute notebook 05 to perform sensitivity analysis.

The prediction evaluation notebooks must use the creator-disjoint prediction file:

`resultados/previsoes/criadores_comum_total.parquet`

Update notebook input paths when necessary.

The sensitivity analysis outputs are stored in:

`resultados/sensibilidade_criadores/`

The sensitivity analysis evaluates test subsets restricted to the training-set 99th and 95th percentiles of day-30 views, without retraining the models.

## 9. Main Results

Among the 22,336 eligible trajectories, 71.73% reached their highest observed daily view gain on day 2.

The LSTM achieved the lowest observed MAE across the three observation windows in the full test set.

| Observations | Model | Features | MAE (views) |
|---:|---|---|---:|
| 3 | LSTM | T | 2,376.19 |
| 5 | LSTM | T + P + C | 1,538.07 |
| 7 | LSTM | T + P | 1,495.73 |

Although the seven-observation LSTM achieved the lowest observed MAE, its advantage over the historical-gain baseline remained inconclusive.

Additional creator and content features did not consistently improve prediction performance.

Sensitivity analysis demonstrated that high-view-count videos substantially influenced model rankings.

In the subset restricted to videos at or below the training-set 95th percentile of day-30 views, traffic-only Ridge regression achieved the lowest MAE across all observation windows.

## 10. Additional Experiments

The repository also supports experimental scenarios beyond the main creator-disjoint evaluation.

### 10.1. Chronological Evaluation

A reduced experiment can be used to verify the training and evaluation pipeline:

```powershell
& $python scripts\treinar_modelos.py --modelos ultimo historico ridge --atributos trafego
& $python scripts\avaliar_previsoes.py resultados\previsoes\comum_total.parquet
```

To evaluate all models and observation windows under the default chronological protocol:

```powershell
& $python scripts\treinar_modelos.py
& $python scripts\avaliar_previsoes.py resultados\previsoes\comum_total.parquet
```

The default experiment and the reduced experiment use the same prediction output file.

Chronological cutoff dates are controlled by `configs/experimento.yaml`. When dates are not specified, the script determines the cutoffs from the common sample.

If an experimental set is empty, adjust the cutoff dates to ensure that day-30 observations are available for training and validation videos before the corresponding subsequent periods.

### 10.2. Complementary Scenarios

```powershell
& $python scripts\treinar_modelos.py --amostra por_janela
& $python scripts\treinar_modelos.py --formulacao restante
& $python scripts\treinar_modelos.py --autores-novos
```

These commands evaluate window-specific samples, remaining view growth prediction, and reserved creators, respectively.

To evaluate each scenario, pass the corresponding prediction file to `scripts\avaliar_previsoes.py`.

These scenarios are complementary and should not be confused with the main experimental protocol reported in the article.

## 11. Publication and Citation

**View Growth Dynamics and Early Popularity Prediction of TikTok Videos**

Sthefany do Socorro Souza da Silva, Kaio Alexandre Silva Lima, and Tiago Eugenio de Melo (2026).

State University of Amazonas (UEA), Brazil.

Preprint: [Zenodo](<ZENODO_DOI_URL>)

## 12. License

The original dataset is distributed under the [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/) license.

The dataset license is independent of the licensing terms applicable to the source code in this repository.
