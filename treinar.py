"""Passos 1-3: treina baseline e redes, escolhe o limiar na validação,
abre o cofre (teste) UMA vez e salva tudo que o app precisa.
Uso: coloque creditcard.csv na mesma pasta e rode: python treinar.py"""
import json
import joblib
import numpy as np
import pandas as pd
import keras
from keras import layers
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
keras.utils.set_random_seed(SEED)

df = pd.read_csv("creditcard.csv")
X, y = df.drop(columns="Class"), df["Class"]
colunas = list(X.columns)

# 🔒 cofre: 60% treino / 20% validação / 20% teste, estratificado
X_resto, X_teste, y_resto, y_teste = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)
X_treino, X_valid, y_treino, y_valid = train_test_split(
    X_resto, y_resto, test_size=0.25, random_state=SEED, stratify=y_resto)

escala = StandardScaler().fit(X_treino)
Xt, Xv = escala.transform(X_treino), escala.transform(X_valid)

def metricas(y_real, prob, lim=0.5):
    pred = (prob >= lim).astype(int)
    return (recall_score(y_real, pred), precision_score(y_real, pred, zero_division=0),
            average_precision_score(y_real, prob))

# ===== Baselines =====
dummy = DummyClassifier(strategy="most_frequent").fit(Xt, y_treino)
print("Dummy (nunca é fraude) - acurácia val:", round(dummy.score(Xv, y_valid), 4), "| recall: 0")
logi = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Xt, y_treino)
r, p, a = metricas(y_valid, logi.predict_proba(Xv)[:, 1])
print(f"Logística - recall {r:.3f} | precisão {p:.3f} | AUC-PR {a:.3f}")
base_auc = a

# ===== Redes =====
n0, n1 = np.bincount(y_treino)
pesos = {0: len(y_treino) / (2 * n0), 1: len(y_treino) / (2 * n1)}

registros, melhor, melhor_auc = [], None, -1
for neuronios in [16, 32, 64]:
    keras.utils.set_random_seed(SEED)
    rede = keras.Sequential([
        keras.Input(shape=(Xt.shape[1],)),
        layers.Dense(neuronios, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(neuronios // 2, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    rede.compile(optimizer="adam", loss="binary_crossentropy",
                 metrics=[keras.metrics.AUC(curve="PR", name="auc_pr")])
    parada = keras.callbacks.EarlyStopping(monitor="val_auc_pr", mode="max",
                                           patience=10, restore_best_weights=True)
    hist = rede.fit(Xt, y_treino, validation_data=(Xv, y_valid), epochs=200,
                    batch_size=2048, class_weight=pesos, verbose=0, callbacks=[parada])
    prob_v = rede.predict(Xv, verbose=0).ravel()
    r, p, a = metricas(y_valid, prob_v)
    registros.append({"neuronios": neuronios, "recall_val": round(r, 4),
                      "precisao_val": round(p, 4), "auc_pr_val": round(a, 4),
                      "epocas": len(hist.history["loss"])})
    print(registros[-1])
    pd.DataFrame(hist.history).to_csv(f"curvas_{neuronios}.csv", index=False)
    if a > melhor_auc:
        melhor, melhor_auc, melhor_n, prob_v_melhor = rede, a, neuronios, prob_v

pd.DataFrame(registros).to_csv("experimentos.csv", index=False)

# ===== Limiar escolhido na VALIDAÇÃO (maximiza F1) =====
prec, rec, lims = precision_recall_curve(y_valid, prob_v_melhor)
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
limiar = float(lims[np.argmax(f1)])
print(f"Melhor rede: {melhor_n} neurônios | limiar (validação): {limiar:.3f}")

# ===== 🔒 Abrir o cofre (uma única vez) =====
Xe = escala.transform(X_teste)
prob_e = melhor.predict(Xe, verbose=0).ravel()
pred_e = (prob_e >= limiar).astype(int)
tn, fp, fn, tp = confusion_matrix(y_teste, pred_e).ravel()
rec_e, prec_e = recall_score(y_teste, pred_e), precision_score(y_teste, pred_e, zero_division=0)
auc_e = average_precision_score(y_teste, prob_e)
rec_b = recall_score(y_teste, logi.predict(Xe))
prec_b = precision_score(y_teste, logi.predict(Xe), zero_division=0)

frase = (f"De cada 100 fraudes, a rede pegou {rec_e*100:.0f}; "
         f"a cada 100 alertas, {prec_e*100:.0f} eram fraude de verdade.")
print("\nTESTE:", frase)
print("Matriz de confusão [[TN FP],[FN TP]]:", [[int(tn), int(fp)], [int(fn), int(tp)]])
print(f"Baseline logística no teste: recall {rec_b:.3f} | precisão {prec_b:.3f}")

# ===== Salvar produto =====
melhor.save("modelo.keras")
joblib.dump(escala, "escala.joblib")
json.dump({"colunas": colunas, "limiar": limiar, "neuronios": melhor_n,
           "teste": {"recall": rec_e, "precisao": prec_e, "auc_pr": auc_e,
                     "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
           "baseline_teste": {"recall": rec_b, "precisao": prec_b},
           "frase": frase}, open("config.json", "w"), indent=2)

# exemplos para a tela (todas as fraudes do teste + 200 normais)
fraudes = X_teste[y_teste == 1].assign(Class=1)
normais = X_teste[y_teste == 0].sample(200, random_state=SEED).assign(Class=0)
pd.concat([fraudes, normais]).sample(frac=1, random_state=SEED).to_csv("exemplos.csv", index=False)
print("Salvos: modelo.keras, escala.joblib, config.json, exemplos.csv, experimentos.csv")
