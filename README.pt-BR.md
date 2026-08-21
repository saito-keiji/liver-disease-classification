# Predição de Doença Hepática Utilizando Aprendizado de Máquina: Um Projeto Completo de Classificação

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)
![Status](https://img.shields.io/badge/Status-Completed-success)

Um projeto completo de aprendizado de máquina que investiga o uso de biomarcadores clínicos para identificar pacientes com doença hepática por meio de modelos de classificação supervisionada.

O projeto segue um fluxo de trabalho completo em ciência de dados, abrangendo análise exploratória dos dados, avaliação da qualidade dos dados, pré-processamento, otimização de hiperparâmetros, comparação entre modelos e avaliação não enviesada em um conjunto de teste independente.

Dois métodos de ensemble baseados em árvores — **Random Forest** e **Gradient Boosting** — são avaliados sob diferentes estratégias de pré-processamento. Seu desempenho é comparado utilizando **recall**, uma métrica escolhida por priorizar a correta identificação de pacientes com doença hepática.

Este repositório foi desenvolvido como um projeto de portfólio para demonstrar habilidades práticas em aprendizado de máquina e o processo completo de desenvolvimento de um problema de classificação supervisionada utilizando Python e o ecossistema *scikit-learn*.

## Destaques

* Desenvolveu um fluxo de trabalho completo de aprendizado de máquina para classificação de doença hepática.
* Investigou possíveis problemas de qualidade dos dados por meio da identificação de observações suspeitas e da adoção de decisões de pré-processamento fundamentadas em evidências antes do treinamento dos modelos.
* Realizou análise exploratória dos dados (EDA) para investigar a distribuição das variáveis, seus relacionamentos e o desbalanceamento entre as classes.
* Comparou diferentes estratégias de pré-processamento, incluindo **Robust Scaling**, **transformação logarítmica** e **Quantile Transformer**.
* Otimizou hiperparâmetros dos modelos utilizando **GridSearchCV** combinado com **validação cruzada estratificada**.
* Avaliou e comparou os classificadores **Random Forest** e **Gradient Boosting** utilizando **recall** como principal métrica de desempenho.
* Realizou uma avaliação não enviesada em um conjunto de teste independente para avaliar a capacidade de generalização dos modelos.
* Documentou todas as etapas do projeto com explicações, visualizações e interpretação dos resultados.

## Tecnologias

O projeto foi desenvolvido utilizando as seguintes bibliotecas e ferramentas:

- Python 3.12
- NumPy: computação numérica
- Pandas: manipulação e análise de dados
- Matplotlib: visualização de dados
- Seaborn: visualização estatística de dados
- Scikit-learn: aprendizado de máquina, pré-processamento e avaliação de modelos
- Statsmodels: análise estatística
- Jupyter Notebook: análise interativa e documentação

## Conjunto de Dados

Este projeto utiliza o **Indian Liver Patient Dataset (ILPD)**, um conjunto de dados público contendo registros clínicos de pacientes coletados na região nordeste de Andhra Pradesh, Índia.

O conjunto de dados é composto por **583 registros de pacientes**, cada um descrito por informações demográficas e biomarcadores laboratoriais comumente utilizados na avaliação de doenças hepáticas. O objetivo é prever se um paciente apresenta doença hepática com base nessas medidas clínicas.

### Resumo do Conjunto de Dados

| Item                 | Descrição                                    |
| -------------------- | -------------------------------------------- |
| Registros            | 583 pacientes                                |
| Variáveis preditoras | 10 variáveis preditoras                      |
| Variável alvo        | Presença de doença hepática                  |
| Fonte                | Kaggle (Indian Liver Patient Dataset – ILPD) |

As variáveis preditoras incluem informações demográficas (idade e gênero) e diversos biomarcadores laboratoriais, como bilirrubina total, bilirrubina direta, fosfatase alcalina, alanina aminotransferase (SGPT), aspartato aminotransferase (SGOT), proteína total, albumina e a razão albumina/globulina.

Antes do desenvolvimento dos modelos, o conjunto de dados foi explorado para identificar o desbalanceamento entre as classes, investigar possíveis problemas de qualidade dos dados, analisar a distribuição das variáveis e examinar os relacionamentos entre os atributos clínicos.

**Fonte do Conjunto de Dados**

- [Indian Liver Patient Dataset (ILPD) – Kaggle](https://www.kaggle.com/datasets/fatemehmehrparvar/liver-disorders/data)

## Fluxo de Trabalho do Projeto

O projeto segue um fluxo de trabalho completo de aprendizado de máquina supervisionado, desde a exploração dos dados até a avaliação do modelo final.

```text
Conjunto de Dados
        ↓
Análise Exploratória dos Dados
        ↓
Investigação da Qualidade dos Dados
        ↓
Pré-processamento dos Dados
        ↓
Treinamento dos Modelos e Otimização de Hiperparâmetros
        ↓
Comparação dos Modelos
        ↓
Avaliação no Conjunto de Teste Independente
```

A seleção dos modelos foi realizada utilizando o *GridSearchCV* com *validação cruzada estratificada de cinco dobras*, otimizando a métrica *recall*. A configuração com melhor desempenho foi então avaliada em um conjunto de teste independente para analisar sua capacidade de generalização.

## Principais Achados

A análise exploratória dos dados forneceu informações importantes sobre as características do conjunto de dados antes do desenvolvimento dos modelos.

* O conjunto de dados apresenta **desbalanceamento entre as classes**, com a maioria dos pacientes pertencendo à classe de doença hepática.
* A maioria dos biomarcadores bioquímicos apresenta **distribuições assimétricas à direita** e **valores extremos**, o que motivou a avaliação de diferentes estratégias de pré-processamento.
* Foram observadas fortes correlações entre alguns biomarcadores bioquímicos, particularmente entre a **Bilirrubina Total (TB)** e a **Bilirrubina Direta (DB)**, o que é consistente com sua relação fisiológica.

<p align="center">
  <img src="images/heatmap.png" width="700">
</p>

***Figura 1**. Matriz de correlação de Spearman mostrando fortes relações entre diversos biomarcadores bioquímicos, particularmente entre a bilirrubina total e a bilirrubina direta.*

* A investigação detalhada de uma observação suspeita demonstrou a importância de uma **avaliação da qualidade dos dados baseada em evidências** antes do desenvolvimento dos modelos.
* Quatro diferentes representações dos dados (original, **Robust Scaling**, transformação logarítmica e **Quantile Transformer**) foram comparadas para avaliar seu impacto no desempenho dos modelos.

## Resultados

A tabela a seguir resume a configuração com melhor desempenho para cada algoritmo avaliado.

| Modelo            | Melhor Estratégia de Pré-processamento              | Recall na Validação Cruzada | Recall no Teste Independente |
| :---------------- | :-------------------------------------------------- | --------------------------: | ---------------------------: |
| Random Forest     | Robust Scaling                                      | 0.9033                      | 0.9157                       |
| Gradient Boosting | Todas as estratégias de pré-processamento avaliadas | 0.9879                      | 0.9880                       |

<p align="center">
  <img src="images/results.png" width="700">
</p>

***Figura 2**. Comparação do recall obtido durante a validação cruzada e no conjunto de teste independente para os modelos *Random Forest* e *Gradient Boosting* com melhor desempenho.*

O *Gradient Boosting* apresentou o maior **recall**, mantendo desempenho praticamente idêntico no conjunto de teste independente, o que indica boa capacidade de generalização. Em contrapartida, o *Random Forest* apresentou apenas pequena sensibilidade às estratégias de pré-processamento avaliadas, o que é consistente com a robustez de métodos baseados em árvores em relação ao escalonamento das variáveis e a transformações monotônicas.

### Resumo

- O **Gradient Boosting** alcançou o maior **recall** durante a validação cruzada e manteve desempenho praticamente idêntico no conjunto de teste independente, indicando boa capacidade de generalização para novos dados.
- O **Random Forest** também apresentou bons resultados, embora seu **recall** tenha permanecido consistentemente inferior ao do **Gradient Boosting**.
- As diferentes estratégias de pré-processamento exerceram **pouca influência** sobre o desempenho de ambos os modelos, sugerindo que esses métodos de ensemble baseados em árvores são robustos às transformações de dados avaliadas.

## Estrutura do Repositório

```text
.
├── README.md
├── README.pt-BR.md
├── notebooks/
│   ├── liver_disease_classification_en.ipynb
│   └── liver_disease_classification_pt_BR.ipynb
├── data/
│   └── indian_liver_patient.csv
├── images/
├── requirements.txt
└── LICENSE
```

| Item                 | Descrição                                                            |
| -------------------- | -------------------------------------------------------------------- |
| **README.md**        | Documentação do projeto em inglês.                                   |
| **README.pt-BR.md**  | Documentação do projeto em português brasileiro.                     |
| **notebooks/**       | Notebooks Jupyter contendo o projeto completo em inglês e português. |
| **data/**            | Conjunto de dados utilizado no projeto.                              |
| **images/**          | Figuras e ilustrações utilizadas na documentação.                    |
| **requirements.txt** | Pacotes Python necessários para reproduzir o projeto.                |
| **LICENSE**          | Licença do projeto.                                                  |

## Como Executar o Projeto

Desenvolvido e testado com **Python 3.12**.

### Clone o repositório

```bash
git clone https://github.com/saito-keiji/liver-disease-classification.git
```

### Crie um ambiente virtual (recomendado)

```bash
python -m venv .venv
```

Ative o ambiente virtual:

**Windows**

```bash
.venv\Scripts\activate
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### Instale as dependências

Os pacotes necessários estão listados no arquivo `requirements.txt`.

```bash
pip install -r requirements.txt
```

Esse comando instala todas as bibliotecas necessárias para reproduzir a análise.

### Inicie o Jupyter

```bash
jupyter notebook
```

ou

```bash
jupyter lab
```

Em seguida, abra o notebook correspondente ao idioma de sua preferência:

- `notebooks/liver_disease_classification_en.ipynb`
- `notebooks/liver_disease_classification_pt_BR.ipynb`

## Trabalhos Futuros

Diversas extensões podem ser exploradas para ampliar este projeto, incluindo:

- avaliar algoritmos adicionais de aprendizado de máquina, como **XGBoost**, **LightGBM** e **CatBoost**;
- aplicar otimização Bayesiana para ajuste de hiperparâmetros;
- investigar técnicas de seleção de atributos;
- avaliar métricas de desempenho adicionais, como **ROC AUC** e **Precision-Recall AUC**;
- validar os modelos em conjuntos de dados independentes (*validação externa*).

## Autor

**Marcelo Keiji Saito**

- **GitHub:** https://github.com/saito-keiji
- **ORCID:** https://orcid.org/0009-0006-6069-2549

## Licença

Este projeto está licenciado sob a **Licença MIT**. Consulte o arquivo `LICENSE` para mais detalhes.

## Considerações Finais

Obrigado por visitar este repositório. Espero que este projeto seja útil para aprendizado, discussão ou inspiração. Sugestões e críticas construtivas são sempre bem-vindas.
