# Model Card · Detector de Fraude em Cartão

## Visão geral

| | |
|---|---|
| **Nome** | Detector de fraude NeuroStartup |
| **Tipo** | Rede neural densa (Keras), classificação binária |
| **Entrada** | 30 colunas de uma transação: `Time`, `Amount` e `V1`–`V28` (anônimas) |
| **Saída** | Probabilidade (0 a 1) de a transação ser fraude |
| **Decisão** | Alerta se a probabilidade ≥ limiar (escolhido na validação) |
| **Versão** | 1.0 · projeto acadêmico |
| **Autores** | _nomes e R.A. do grupo (iguais aos do README)_ |

## Uso pretendido

- Priorizar transações suspeitas para **revisão por analistas humanos**.
- Demonstração educacional de rede neural com dados desbalanceados.

## ❌ Não usar para

- **Bloquear cartão ou negar compra automaticamente**, sem revisão humana. Falsos alertas atrapalham clientes honestos.
- **Usar em produção real.** É um projeto de aula.
- **Aplicar a dados de outro banco, país ou época.** O modelo só viu cartões europeus de 2013.
- **Decidir sobre pessoas** (crédito, contratação, cobrança ou acusação de fraude).
- **Usar com colunas diferentes** das 30 originais: `V1`–`V28` vêm de uma transformação (PCA) específica deste dataset.

## Dados

- **Fonte:** Credit Card Fraud Detection (Kaggle / ULB e Worldline).
- **Tamanho:** 284.807 transações, 492 fraudes (0,17%).
- **Período:** 2 dias, setembro de 2013, cartões europeus.
- **Divisão:** 60% treino, 20% validação, 20% teste, estratificada por `Class`.
- **Pré-processamento:** `StandardScaler` ajustado só no treino.

## Treinamento

- **Arquiteturas testadas:** Dense(N, relu) → Dropout(0,2) → Dense(N/2, relu) → Dense(1, sigmoid), com N = 16, 32 e 64.
- **Perda:** `binary_crossentropy`, com `class_weight` para compensar o desbalanceamento.
- **Early stopping:** monitora `val_auc_pr` (paciência 10).
- **Seleção:** melhor AUC-PR na validação. O limiar maximiza o F1 na validação.
- **Semente:** 42.

## Desempenho

> ⚠️ Preencham com os números reais do `treinar.py`.

Medido no conjunto de teste, aberto uma única vez:

| Métrica | Rede neural | Baseline (regressão logística) |
|---------|-------------|--------------------------------|
| Recall | _ | _ |
| Precisão | _ | _ |
| AUC-PR | _ | – |

Matriz de confusão: _TN = _, FP = _, FN = _, TP = _

**Em linguagem de negócio:** _"De cada 100 fraudes, a rede pegou __; a cada 100 alertas, __ eram fraude de verdade."_

A **acurácia não é usada**: um modelo que nunca aponta fraude já teria cerca de 99,8%.

## Limitações e riscos

- **Poucos exemplos de fraude** (492): as métricas no teste têm incerteza grande, pois o teste tem cerca de 98 fraudes.
- **Dados antigos e de curto período:** padrões de fraude mudam com o tempo (concept drift).
- **Falsos negativos:** fraudes não detectadas continuam passando. Nenhum limiar zera esse risco.
- **Falsos positivos:** alertas indevidos geram custo de revisão e incômodo ao cliente. Baixar o limiar pega mais fraudes, mas aumenta os alarmes falsos.
- **Pouca explicabilidade:** como as colunas são anônimas, não dá para dizer ao analista *por que* uma transação foi marcada.
- **Viés e equidade:** não há dados demográficos, então não foi possível avaliar diferenças entre grupos de clientes.

## Cuidados com vazamento de dados

O teste só foi usado uma vez, ao final. Escala, escolha da arquitetura e escolha do limiar usaram apenas treino e validação.

## Como usar

```python
import json, joblib, keras, pandas as pd
modelo = keras.models.load_model("modelo.keras")
escala = joblib.load("escala.joblib")
cfg = json.load(open("config.json"))

def prever(transacao: pd.DataFrame) -> float:
    return float(modelo.predict(escala.transform(transacao[cfg["colunas"]]), verbose=0)[0, 0])
```

## Contato

_E-mail ou GitHub do grupo._
