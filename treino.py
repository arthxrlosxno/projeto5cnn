import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(42)

os.makedirs("resultados", exist_ok=True)
os.makedirs("dados", exist_ok=True)

transformacao = transforms.ToTensor()
treino_dados = datasets.MNIST(root="dados", train=True, download=True, transform=transformacao)
teste_dados = datasets.MNIST(root="dados", train=False, download=True, transform=transformacao)
treino_lotes = DataLoader(treino_dados, batch_size=128, shuffle=True)
teste_lotes = DataLoader(teste_dados, batch_size=128, shuffle=False)

cnn_1bloco_16_k3 = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(16 * 14 * 14, 10),  # 14x14 depois do pool
)

cnn_1bloco_32_k3 = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(32 * 14 * 14, 10),  # 14x14 depois do pool
)

cnn_1bloco_16_k5 = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=5, padding=2),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(16 * 14 * 14, 10),  # 14x14 depois do pool
)

cnn_2blocos = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(32 * 7 * 7, 10),  # 28 -> 14 -> 7
)

cnn_2blocos_dropout = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Dropout(0.5),
    nn.Linear(32 * 7 * 7, 10),  # 28 -> 14 -> 7
)

cnn_3blocos = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(32, 64, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(64 * 3 * 3, 10),  # 28 -> 14 -> 7 -> 3
)

mlp_128 = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)


def contar_parametros(modelo):
    total = 0
    for parametro in modelo.parameters():
        total = total + parametro.numel()
    return total


def treinar(modelo):
    modelo.train()
    otimizador = torch.optim.Adam(modelo.parameters(), lr=1e-3)
    perda_fn = nn.CrossEntropyLoss()  # espera a saida linear, sem softmax
    for epoca in range(1, 6):
        for imagens, rotulos in treino_lotes:
            otimizador.zero_grad()
            saida = modelo(imagens)
            perda = perda_fn(saida, rotulos)
            perda.backward()
            otimizador.step()
        print("  epoca", epoca, "concluida", flush=True)


def avaliar(modelo):
    modelo.eval()
    acertos = 0
    total = 0
    matriz = []
    for i in range(10):
        matriz.append([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    previstos = []
    reais = []
    with torch.no_grad():
        for imagens, rotulos in teste_lotes:
            saida = modelo(imagens)
            previsto = saida.argmax(dim=1)  # indice da maior saida, a classe prevista
            acertos = acertos + (previsto == rotulos).sum().item()
            total = total + rotulos.size(0)
            for real, pred in zip(rotulos.tolist(), previsto.tolist()):
                matriz[real][pred] = matriz[real][pred] + 1
                previstos.append(pred)
                reais.append(real)
    acuracia = acertos / total
    return acuracia, matriz, previstos, reais


def acerto_por_classe(matriz):
    acertos = []
    for classe in range(10):
        total_classe = 0
        for predito in range(10):
            total_classe = total_classe + matriz[classe][predito]
        acertos.append(matriz[classe][classe] / total_classe)
    return acertos


cnns = [
    ("cnn_1bloco_16_k3", cnn_1bloco_16_k3),
    ("cnn_1bloco_32_k3", cnn_1bloco_32_k3),
    ("cnn_1bloco_16_k5", cnn_1bloco_16_k5),
    ("cnn_2blocos", cnn_2blocos),
    ("cnn_2blocos_dropout", cnn_2blocos_dropout),
    ("cnn_3blocos", cnn_3blocos),
]

resultados_cnn = []
for nome, modelo in cnns:
    print(nome, flush=True)
    print("  parametros:", contar_parametros(modelo), flush=True)
    treinar(modelo)
    acuracia, matriz, previstos, reais = avaliar(modelo)
    print("  acuracia:", round(acuracia, 4), flush=True)
    resultados_cnn.append({
        "nome": nome,
        "acuracia": acuracia,
        "parametros": contar_parametros(modelo),
        "matriz": matriz,
        "previstos": previstos,
        "reais": reais,
    })


def pegar_acuracia(item):
    return item["acuracia"]


ranking = resultados_cnn.copy()
ranking.sort(key=pegar_acuracia, reverse=True)
top1 = ranking[0]
top2 = ranking[1]

acertos1 = acerto_por_classe(top1["matriz"])
acertos2 = acerto_por_classe(top2["matriz"])
diferenca = []
for classe in range(10):
    diferenca.append(acertos1[classe] - acertos2[classe])

discordam = 0
discordam_por_classe = []
for classe in range(10):
    discordam_por_classe.append(0)
for real, pred_top1, pred_top2 in zip(top1["reais"], top1["previstos"], top2["previstos"]):
    if pred_top1 != pred_top2:
        discordam = discordam + 1
        discordam_por_classe[real] = discordam_por_classe[real] + 1

exemplos = []
ja_escolhi = []
for classe in range(10):
    ja_escolhi.append(False)

for i in range(len(top1["reais"])):
    real = top1["reais"][i]
    pred1 = top1["previstos"][i]
    pred2 = top2["previstos"][i]
    if pred1 == pred2:
        continue
    if ja_escolhi[real]:
        continue
    ja_escolhi[real] = True
    imagem, rotulo = teste_dados[i]
    if rotulo != real:
        raise Exception("a ordem do teste nao bate com as previsoes")
    exemplos.append({
        "indice": i,
        "real": real,
        "pred1": pred1,
        "pred2": pred2,
        "imagem": imagem,
    })

print("mlp_128", flush=True)
print("  parametros:", contar_parametros(mlp_128), flush=True)
treinar(mlp_128)
acuracia_mlp, matriz_mlp, previstos_mlp, reais_mlp = avaliar(mlp_128)
print("  acuracia:", round(acuracia_mlp, 4), flush=True)
parametros_mlp = contar_parametros(mlp_128)

print()
print(f"{'nome':<24} {'acuracia':>10} {'parametros':>12}")
for item in resultados_cnn:
    print(f"{item['nome']:<24} {item['acuracia']:>10.4f} {item['parametros']:>12}")
print(f"{'mlp_128':<24} {acuracia_mlp:>10.4f} {parametros_mlp:>12}")
print()
print("top 1:", top1["nome"], round(top1["acuracia"], 4))
print("top 2:", top2["nome"], round(top2["acuracia"], 4))
print("discordam em", discordam, "imagens do teste")
print("cnn vencedora", top1["nome"], round(top1["acuracia"], 4), "parametros", top1["parametros"])
print("mlp_128", round(acuracia_mlp, 4), "parametros", parametros_mlp)

with open("resultados/busca.csv", "w", encoding="utf-8") as arquivo:
    arquivo.write("nome,acuracia,parametros\n")
    for item in resultados_cnn:
        arquivo.write(f"{item['nome']},{item['acuracia']},{item['parametros']}\n")
    arquivo.write(f"mlp_128,{acuracia_mlp},{parametros_mlp}\n")

modelos_json = []
for item in resultados_cnn:
    modelos_json.append({
        "nome": item["nome"],
        "acuracia": item["acuracia"],
        "parametros": item["parametros"],
    })
modelos_json.append({
    "nome": "mlp_128",
    "acuracia": acuracia_mlp,
    "parametros": parametros_mlp,
})

resumo = {
    "modelos": modelos_json,
    "top1_nome": top1["nome"],
    "top1_acuracia": top1["acuracia"],
    "top1_parametros": top1["parametros"],
    "top1_matriz": top1["matriz"],
    "top1_acerto_por_classe": acertos1,
    "top2_nome": top2["nome"],
    "top2_acuracia": top2["acuracia"],
    "top2_parametros": top2["parametros"],
    "top2_matriz": top2["matriz"],
    "top2_acerto_por_classe": acertos2,
    "diferenca_acerto_por_classe": diferenca,
    "discordancia": discordam,
    "discordancia_por_classe": discordam_por_classe,
    "mlp_acuracia": acuracia_mlp,
    "mlp_parametros": parametros_mlp,
    "mlp_matriz": matriz_mlp,
    "exemplos": [],
}

for ex in exemplos:
    resumo["exemplos"].append({
        "indice": ex["indice"],
        "real": ex["real"],
        "top1": ex["pred1"],
        "top2": ex["pred2"],
    })

with open("resultados/resumo.json", "w", encoding="utf-8") as arquivo:
    json.dump(resumo, arquivo, indent=2)

fig, eixos = plt.subplots(1, 2, figsize=(12, 5))
for eixo, item in zip(eixos, [top1, top2]):
    imagem = eixo.imshow(item["matriz"], cmap="Blues")
    eixo.set_title(item["nome"])
    eixo.set_xlabel("previsto")
    eixo.set_ylabel("real")
    eixo.set_xticks(range(10))
    eixo.set_yticks(range(10))
    for linha in range(10):
        for coluna in range(10):
            valor = item["matriz"][linha][coluna]
            if valor > 100:
                cor_texto = "white"
            else:
                cor_texto = "black"
            eixo.text(coluna, linha, str(valor), ha="center", va="center", fontsize=6, color=cor_texto)
    fig.colorbar(imagem, ax=eixo, fraction=0.046)
fig.tight_layout()
fig.savefig("resultados/matrizes.png", dpi=150)
plt.close(fig)

nomes = []
acuracias = []
parametros = []
for item in resultados_cnn:
    nomes.append(item["nome"])
    acuracias.append(item["acuracia"])
    parametros.append(item["parametros"])
nomes.append("mlp_128")
acuracias.append(acuracia_mlp)
parametros.append(parametros_mlp)

menor_acuracia = acuracias[0]
for valor in acuracias:
    if valor < menor_acuracia:
        menor_acuracia = valor

fig, eixos = plt.subplots(1, 2, figsize=(12, 5))
eixos[0].bar(range(len(nomes)), acuracias)
eixos[0].set_xticks(range(len(nomes)))
eixos[0].set_xticklabels(nomes, rotation=40, ha="right")
eixos[0].set_ylabel("acurácia")
eixos[0].set_ylim(menor_acuracia - 0.02, 1.0)
eixos[0].set_title("Acurácia no teste")
eixos[1].bar(range(len(nomes)), parametros)
eixos[1].set_xticks(range(len(nomes)))
eixos[1].set_xticklabels(nomes, rotation=40, ha="right")
eixos[1].set_ylabel("parâmetros")
eixos[1].set_title("Número de parâmetros")
fig.tight_layout()
fig.savefig("resultados/comparacao.png", dpi=150)
plt.close(fig)


fig, eixos = plt.subplots(2, 5, figsize=(12, 5.5))
for n in range(10):
    linha = n // 5
    coluna = n % 5
    eixo = eixos[linha][coluna]
    if n >= len(exemplos):
        eixo.set_axis_off()
        continue
    ex = exemplos[n]
    eixo.imshow(ex["imagem"].squeeze(), cmap="gray", vmin=0, vmax=1)
    eixo.set_title(
        f"real {ex['real']}\n{top1['nome']}: {ex['pred1']}\n{top2['nome']}: {ex['pred2']}",
        fontsize=7,
    )
    eixo.set_xticks([])
    eixo.set_yticks([])
    print(
        "exemplo",
        ex["indice"],
        "real",
        ex["real"],
        top1["nome"],
        ex["pred1"],
        top2["nome"],
        ex["pred2"],
        flush=True,
    )
fig.tight_layout()
fig.savefig("resultados/erros.png", dpi=150)
plt.close(fig)

print("arquivos em resultados/", flush=True)
