# Detecção de Fraudes em Cartões de Crédito

Projeto de Ciência de Dados desenvolvido para o desafio da **DIO**, com base nas aulas da Expert Isadora. O objetivo é detectar transações fraudulentas em um dataset real, utilizando as métricas adequadas para um problema altamente desbalanceado, desde a exploração até a explicabilidade com SHAP.

**Autor:** Cleber de Sousa

## 1. Problema de negócio

Fraudes em cartões de crédito são raras. A base contém **284.807 transações**, das quais **492 (0,17%)** são fraudes. Se o classificador prever sempre que todas são legítimas, terá uma acurácia superior a 99%, mas não encontrará nenhuma fraude.

Em vez de priorizar a acurácia, o projeto avalia a classe positiva (fraude):

- **Recall:** proporção das fraudes reais que foram identificadas.
- **Precisão:** proporção dos alertas que de fato correspondem a fraudes.
- **F1-score:** média harmônica entre precisão e recall.
- **Average Precision (AP):** resumo da curva Precision-Recall; útil quando a classe positiva é rara.
- **ROC-AUC:** capacidade de separar as classes ao variar o limiar.

Uma solução precisa equilibrar fraudes perdidas (falsos negativos) e transações normais sinalizadas (falsos positivos).

## 2. Dados e metodologia

O dataset é carregado diretamente pelo pandas a partir da [fonte disponibilizada pelo desafio](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv). Ele não é incluído no repositório.

- `Time`: tempo decorrido desde a primeira transação.
- `Amount`: valor da transação.
- `V1` a `V28`: componentes anonimizados por PCA.
- `Class`: 0 para normal e 1 para fraude.

O fluxo utilizado foi:

1. Análise exploratória e verificação da distribuição das classes.
2. Criação de `LogAmount` com `np.log1p(Amount)`, substituindo o valor original.
3. Divisão estratificada em treino (70%) e teste (30%); do treino, 20% para validação.
4. Padronização com `StandardScaler` dentro dos pipelines de regressão logística, ajustada apenas no treino.
5. Treinamento de regressão logística, Random Forest (`class_weight='balanced'`) e XGBoost (`scale_pos_weight=10`).
6. Comparação de undersampling e SMOTE, aplicados exclusivamente no conjunto de ajuste.
7. Ajuste de limiar na validação e GridSearchCV estratificado com 3 folds, otimizado pelo recall.
8. Avaliação no teste, curvas ROC e Precision-Recall, matrizes de confusão e explicabilidade SHAP.

### Partições

| Conjunto | Transações | Fraudes | Proporção de fraude |
|---|---:|---:|---:|
| Treino total | 199.364 | 344 | 0,1725% |
| Ajuste | 159.491 | 275 | 0,1724% |
| Validação | 39.873 | 69 | 0,173% |
| Teste | 85.443 | 148 | 0,1732% |

## 3. Resultados

Resultados obtidos na execução com a base real, no conjunto de teste independente. A precisão, o recall e o F1 são sempre da classe **fraude (1)**.

| Modelo | Limiar | Precisão | Recall | F1 | AP | Falsos positivos | Falsos negativos |
|---|---:|---:|---:|---:|---:|---:|---:|
| Referência (sempre normal) | 0,5 | 0,00% | 0,00% | 0,0000 | 0,0017 | 0 | 148 |
| Regressão Logística | 0,5 | 85,98% | 62,16% | 0,7216 | 0,7090 | 15 | 56 |
| Random Forest | 0,5 | 84,73% | 75,00% | 0,7957 | 0,7667 | 20 | 37 |
| XGBoost | 0,5 | 89,92% | 78,38% | 0,8375 | 0,8143 | 13 | 32 |
| Logística + Undersampling | 0,5 | 4,48% | 88,51% | 0,0853 | 0,5355 | 2793 | 17 |
| Logística + SMOTE | 0,5 | 5,99% | 86,49% | 0,1120 | 0,7137 | 2009 | 20 |
| XGBoost otimizado | 0,5 | 76,97% | 79,05% | 0,7800 | 0,6831 | 35 | 31 |
| Regressão Logística | 0,3 | 80,49% | 66,89% | 0,7306 | 0,7090 | 24 | 49 |
| Random Forest | 0,3 | 73,46% | 80,41% | 0,7677 | 0,7667 | 43 | 29 |
| XGBoost | 0,3 | 87,88% | 78,38% | 0,8286 | 0,8143 | 16 | 32 |
| XGBoost otimizado | 0,3 | 73,62% | 81,08% | 0,7717 | 0,6831 | 43 | 28 |

A referência que prevê sempre normal possui acurácia de 99,83%, mas recall zero. A redução do limiar na regressão logística alterou o recall de 62,16% para 66,89%, e os falsos positivos de 15 para 24. A reamostragem mostrou, na prática, que o aumento do recall pode custar precisão: undersampling alcançou 88,51% de recall e 4,48% de precisão; SMOTE alcançou 86,49% e 5,99%, respectivamente.

O maior F1 observado entre os cenários foi **0,8375** (XGBoost (0.5)), enquanto o maior recall foi **88,51%** (Logística + Undersampling (0.5)). Trata-se de uma comparação descritiva, não de uma seleção posterior pelo teste.

### Modelo otimizado e escolha de limiar

A busca com GridSearchCV selecionou `max_depth=3` e `n_estimators=50`, com recall médio em validação cruzada de **81,47%**.

Na validação, o limiar 0,5 obteve recall de 84,06% e precisão de 85,29%. Com 0,3, os valores foram 84,06% e 81,69%. O limiar **0,5** foi escolhido entre os dois por maior recall com precisão mínima ilustrativa de 70% (ou maior F1 caso nenhum atendesse ao piso). Essa regra é uma hipótese didática e foi aplicada antes de consultar o conjunto de teste.

No teste, o XGBoost otimizado com esse limiar apresentou:

- **Recall:** 79,05%
- **Precisão:** 76,97%
- **F1-score:** 0,7800
- **Fraudes detectadas:** 117
- **Fraudes não detectadas:** 31
- **Falsos alertas:** 35

O notebook contém as saídas, relatórios de classificação e gráficos completos, inclusive ROC e Precision-Recall.

## 4. Explicabilidade com SHAP

O modelo XGBoost otimizado foi explicado com SHAP, tanto globalmente quanto para uma transação específica.

- Pela importância do XGBoost, destacaram-se V14, V10, V17.
- Na amostra de explicação (enriquecida em fraudes), os componentes mais influentes em média absoluta de SHAP foram **V14, V4, V10**.
- Na transação de índice 43204, o escore de fraude foi 99,62%. A classe real era 1 e o modelo previu 1. As maiores contribuições positivas vieram de V14, V17, V12; as negativas, de V10, V13, V23.

As contribuições são calculadas na escala de log-odds da saída bruta do modelo. O SHAP explica o comportamento do classificador, não prova a causa da fraude. Como V1–V28 são anonimizadas, não é possível atribuir significado pessoal ou comportamental direto.

## 5. O que foi alterado em relação às aulas

- Prevenção de vazamento de dados: scaler e reamostragem dentro dos pipelines, sem acesso ao teste.
- Conjunto de validação independente para escolha de limiar.
- Inclusão de uma referência ingênua, para evidenciar por que acurácia não é suficiente.
- Experimentos com undersampling e SMOTE comparados por precisão, recall e F1.
- Random Forest em Pipeline e análise do limiar de 0,3.
- Curvas ROC e Precision-Recall comparativas, AP, matrizes de confusão e explicações SHAP global e local.

## 6. Como executar

1. Acesse o [Google Colab](https://colab.research.google.com/).
2. Abra o arquivo [deteccao_fraudes_cartao_credito.ipynb](deteccao_fraudes_cartao_credito.ipynb).
3. Selecione **Ambiente de execução → Executar tudo**.
4. Aguarde o carregamento do CSV e os treinamentos. A primeira célula instala dependências extras quando necessário.

**Tecnologias:** Python, pandas, NumPy, Matplotlib, scikit-learn, imbalanced-learn, XGBoost e SHAP. O notebook utiliza `random_state=42` nos componentes estocásticos relevantes.

Versões verificadas na execução: Python 3.12.16, pandas 2.2.3, scikit-learn 1.8.0, imbalanced-learn 0.14.2, XGBoost 3.5.0 e SHAP 0.54.1. Pequenas variações nas métricas podem ocorrer em outras versões.

## 7. Estrutura do repositório

- [deteccao_fraudes_cartao_credito.ipynb](deteccao_fraudes_cartao_credito.ipynb): código, explicações e saídas de execução.
- [README.md](README.md): documentação do projeto.

O CSV é lido por URL e não deve ser enviado ao GitHub.

## 8. Limitações e próximos passos

A divisão estratificada aleatória segue o desafio, mas não reproduz necessariamente o cenário de produção; é necessário validar regras em períodos posteriores, investigar e agrupar possíveis repetições (que podem superestimar o desempenho se aparecerem em treino e teste), avaliar calibração dos escores e estabelecer custos e capacidade de revisão. Não há identificadores de cartão ou cliente na base anonimizada. Portanto, o projeto é educacional e não está pronto para decisões financeiras operacionais.

**Fonte:** [dataset creditcard.csv](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv).
