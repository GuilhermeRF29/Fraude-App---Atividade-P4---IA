# 💳 NeuroStartup · Detector de Fraude em Cartão

> Uma rede neural que avalia transações de cartão e manda para revisão humana as suspeitas de fraude.

## 👥 Integrantes

| Nome | R.A. |
|------|------|
| Guilherme Rodrigues Felix | 1324846 |
| Bernardo Affonso Rodrigues | 2025115818 |
| Guilherme Souza | 1691678 |
| Isabella Tessarin | 1757061 |
| Daniel Barbosa Alves | 1845274 |

**Desafio escolhido:** 5 · Detectar fraude no cartão

## 🎯 O problema e o "cliente"

O cliente é o time de prevenção a fraudes de um banco ou fintech (como Nubank ou PicPay). Ele recebe milhões de transações e só consegue revisar à mão uma pequena parte. A rede ajuda a decidir **quais transações revisar primeiro**.

O desafio é que só **0,17%** das compras são fraude (492 em 284.807). Um modelo que diz "nunca é fraude" acerta 99,8% e não serve para nada. Por isso medimos **recall** (quantas fraudes a rede pegou) e **precisão** (quantos alertas eram fraude de verdade), não a acurácia.

## 📊 Dados

[Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): transações de cartões europeus em 2 dias de 2013. As colunas `V1` a `V28` são anônimas (resultado de PCA); `Time` e `Amount` são originais; `Class` é a resposta (1 = fraude).

> O arquivo `creditcard.csv` **não** está no repositório (é grande). Baixe pelo link acima e coloque na raiz do projeto.

## 🗂️ Estrutura

| Arquivo | O que é |
|---------|---------|
| `notebook.ipynb` | Notebook rodado: dados, gráficos, baseline, redes, curvas e teste |
| `treinar.py` | Mesmo pipeline em script; gera os arquivos do produto |
| `app.py` | Tela do produto (Streamlit) |
| `experimentos.csv` | Registro das redes testadas (validação) |
| `MODEL_CARD.md` | Ficha do modelo, com limites e "não usar para" |

## ▶️ Como rodar

```bash
pip install -r requirements.txt
# coloque creditcard.csv nesta pasta
python treinar.py          # treina e salva modelo.keras, escala.joblib, config.json, exemplos.csv
streamlit run app.py       # abre a tela no navegador
```

Nenhuma senha ou chave de API é usada no projeto.

## 🔬 Metodologia

1. **Divisão estratificada:** 60% treino, 20% validação, 20% teste (o "cofre"), mantendo a proporção de fraudes em cada parte.
2. **Escala:** `StandardScaler` ajustado só no treino.
3. **Baselines:** `DummyClassifier` (nunca é fraude) e `LogisticRegression(class_weight="balanced")`.
4. **Redes Keras:** 3 arquiteturas (16, 32 e 64 neurônios), com `Dropout`, `class_weight` para o desbalanceamento e early stopping monitorando `val_auc_pr`.
5. **Limiar:** escolhido na **validação** (maximiza F1), nunca no teste.
6. **Cofre:** o teste foi aberto **uma única vez**, com a melhor rede.

## 📈 Resultados

**Validação (`experimentos.csv`)** — limiar padrão 0,5

| Modelo | Recall | Precisão | AUC-PR |
|--------|--------|----------|--------|
| Dummy (nunca é fraude) | 0 | – | – |
| Regressão logística | 0,899 | 0,060 | 0,681 |
| Rede 16 neurônios | 0,849 | 0,064 | 0,686 |
| Rede 32 neurônios | 0,869 | 0,098 | 0,679 |
| **Rede 64 neurônios** | **0,849** | **0,066** | **0,688** |

**Teste (aberto uma vez):** melhor rede = 64 neurônios (maior AUC-PR na validação), limiar = 0,981 (maximiza F1 na validação).

| Modelo | Recall | Precisão | AUC-PR |
|--------|--------|----------|--------|
| Regressão logística (limiar 0,5) | 0,918 | 0,062 | – |
| Rede neural (limiar 0,981) | 0,816 | 0,714 | 0,693 |

**Matriz de confusão (teste):** TN = 56.832, FP = 32, FN = 18, TP = 80

![Matriz de confusão](docs/matriz_confusao.png)

**💬 Frase de negócio:** _"De cada 100 fraudes, a rede pegou 82; a cada 100 alertas, 71 eram fraude de verdade."_

**Gráfico 1 — Transações por classe**

![Transações por classe](docs/grafico1.png)

A fraude é raríssima (cerca de 0,17%). Por isso a acurácia engana: um modelo que diz "nunca é fraude" acerta 99,8% e não pega nenhuma fraude.

**Gráfico 2 — Valor da compra: normal × fraude**

![Valor da compra](docs/grafico2.png)

_(conclusão: escrever depois de ver o gráfico)_

**Curvas de treino da melhor rede (64 neurônios)**

![Curvas de treino](docs/curvas.png)

A AUC-PR de validação foi a mais alta logo na 2ª época (≈0,70) e depois caiu, enquanto a perda de treino continuou diminuindo: sinal de que a rede começava a decorar o treino (overfitting). O early stopping parou na 12ª época e voltou para os pesos da 2ª. Na validação, a rede (AUC-PR 0,688) ficou ligeiramente acima da regressão logística (0,681).

## 🖥️ O produto

Tela em Streamlit: o usuário escolhe uma transação de exemplo, vê a probabilidade de fraude e o veredito (alerta ou liberada) e ajusta o limiar de alerta. Há uma aba com o desempenho no teste.

**Analisar transação:** uma fraude real do conjunto de teste recebe 100% de probabilidade e é encaminhada para revisão humana.

![Tela de análise de transação](docs/print_app1.png)

**Desempenho no teste:** recall, precisão, AUC-PR e matriz de confusão da rede, com a comparação com a regressão logística.

![Tela de desempenho no teste](docs/print_app2.png)

> Como `V1`–`V28` são anônimas, ninguém digita uma transação à mão: a tela usa exemplos do conjunto de teste.

## ⚠️ Limitações

- Dados de 2013, cartões europeus, apenas 2 dias: o modelo não generaliza para outros países ou épocas.
- Só 492 fraudes no total: poucos exemplos, então as métricas variam bastante.
- Os alertas são para **revisão humana**, não para bloqueio automático.

Detalhes no [MODEL_CARD.md](MODEL_CARD.md).

## 🤖 Declaração de uso de IA

> ⚠️ Ajustem para refletir o que o grupo realmente fez.

Usamos o **Claude (Anthropic)** para:
- gerar a primeira versão dos scripts `treinar.py` e `app.py`;
- redigir o rascunho do README e do MODEL_CARD.

O grupo revisou, executou e adaptou todo o código, e sabe explicar cada parte do projeto. Os resultados e as conclusões vêm da execução do nosso próprio treino.

## 📜 Créditos

Dataset: Machine Learning Group, ULB (Université Libre de Bruxelles) e Worldline, via Kaggle.
