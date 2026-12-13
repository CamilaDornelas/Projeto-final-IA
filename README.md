# Detecção de fake news em português com Regressão Logística (TF-IDF)

Projeto da disciplina de **Inteligência Artificial** (IFPB, Campus Esperança).
Esfera de IA: **Aprendizagem de Máquina** (aprendizagem supervisionada / classificação).

Um modelo de **Regressão Logística** recebe o texto de uma notícia transformado em **TF-IDF**
e diz se ela é **falsa** ou **verdadeira**. Cada palavra recebe um peso: pesos positivos
puxam para *falsa*, negativos para *verdadeira*.

## Resultado

| Métrica (teste, 1.440 notícias) | Valor |
|---|---|
| Acurácia | **92,1%** |
| Precisão (classe falsa) | 0,922 |
| Recall (classe falsa) | 0,919 |
| F1 (classe falsa) | 0,921 |

![Matriz de confusão e termos mais importantes](results/matriz_e_pesos.png)

## Como rodar

**Google Colab (recomendado):** abra `fake_news_regressao_logistica.ipynb` no Colab,
envie a pasta `data/` (ou deixe o notebook baixar o corpus sozinho) e execute
*Ambiente de execução → Executar tudo*. Leva menos de 1 minuto, sem GPU.

**Local:**
```bash
pip install -r requirements.txt
jupyter notebook fake_news_regressao_logistica.ipynb
```

## Estrutura

```
├── fake_news_regressao_logistica.ipynb   # todo o projeto (dados → modelo → métricas → teste)
├── Artigo_Fake_News.pdf                  # artigo do projeto
├── data/fakebr.csv                       # corpus Fake.br (versão size_normalized) em um único CSV
├── results/matriz_e_pesos.png            # figura usada no artigo
├── requirements.txt
└── README.md
```

`data/fakebr.csv` tem as colunas: `pair_id` (par falsa/verdadeira do mesmo assunto),
`label` (1 = falsa, 0 = verdadeira), `category` e `text`.

## Metodologia (resumo)

1. **Dados:** Fake.br, versão `size_normalized_texts` (7.200 notícias, 50% falsas), para o modelo não "colar" pelo tamanho do texto.
2. **Divisão 80/20 por par de notícias:** as duas notícias de um mesmo assunto ficam juntas no treino ou no teste.
3. **TF-IDF:** unigramas + bigramas, 20.000 termos.
4. **Regressão Logística:** `C = 10`, escolhido por validação cruzada (5 partes) só no treino.
5. **Avaliação:** acurácia, precisão, recall, F1 e matriz de confusão.

## Dados

Fake.br Corpus (NILC/USP): https://github.com/roneysco/Fake.br-Corpus

> MONTEIRO, R. A.; SANTOS, R. L. S.; PARDO, T. A. S.; ALMEIDA, T. A.; RUIZ, E. E. S.; VALE, O. A.
> Contributions to the Study of Fake News in Portuguese: New Corpus and Automatic Detection Results.
> PROPOR 2018, LNCS v. 11122, p. 324-334.
