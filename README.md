# Projeto 2: WildChat, prefix caching e roteamento de modelos

Este projeto usa conversas reais de usuários com o ChatGPT para estudar duas técnicas comuns em servidores de LLM. A primeira é o **prefix caching**, que reaproveita o que já foi processado nos turnos anteriores de uma conversa. A segunda é o **roteamento de modelos**, que manda prompts simples para um modelo menor e deixa o modelo maior para os prompts complexos.

Como no Projeto 1, o fluxo segue a arquitetura Medalhão e termina num experimento registrado no MLflow. Os quatro notebooks foram executados localmente e estão com as saídas salvas. Os números abaixo foram tirados dessas saídas e dos arquivos de `resultados/`.

## Os dados

Fonte: [allenai/WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M), licença ODC-BY, publicado pelo Allen Institute for AI. O dataset completo tem 14 arquivos Parquet. Aqui usamos 1 shard, `train-00000-of-00014.parquet`.

Diferente do trace da Azure, o WildChat traz o **texto** das mensagens. É isso que permite medir prefixos repetidos e classificar prompts pelo conteúdo.

## Arquitetura Medalhão

| Camada | Notebook | Tabelas Delta | O que faz |
|---|---|---|---|
| Bronze | `notebooks/01_bronze_ingestao_wildchat.ipynb` | `data/delta/bronze_wildchat` | lê o Parquet e grava em Delta com as colunas de controle |
| Prata | `notebooks/02_prata_limpeza_deduplicacao_turnos.ipynb` | `data/delta/prata_mensagens`, `data/delta/prata_conversas` | abre as mensagens em linhas, conta tokens, remove conversas inválidas e deduplica |
| Ouro | `notebooks/03_ouro_prefix_caching_analise.ipynb` | `data/delta/ouro_turnos_prefixo`, `data/delta/ouro_prefixo_por_conversa` | monta o prompt e o prefixo de cada turno e mede o reaproveitamento |
| Modelo | `notebooks/04_mlflow_model_routing.ipynb` | (usa a Prata) | treina classificadores de roteamento e simula custo e latência |

### Bronze

- **59.855 conversas** e **344.806 mensagens**.
- 59.361 `conversation_hash` distintos, ou seja, há hashes repetidos.
- Modelos: 39.840 conversas com `gpt-3.5-turbo-0301` e 20.015 com `gpt-4-0314`.
- Idiomas mais comuns: inglês (29.633), chinês (15.281), russo (5.663). Português aparece com 1.197 conversas.
- Período: 09/04/2023 a 04/05/2023 (UTC).

### Prata

A limpeza partiu de 59.361 conversas distintas:

- 1.247 conversas tinham alguma mensagem vazia;
- 115 tinham estrutura fora do padrão usuário/assistente;
- 1.362 inválidas no total (a união dos dois casos), sobrando 57.999 válidas;
- nenhuma duplicata exata, e 16 duplicatas a mais quando o texto é comparado em minúsculas e sem espaços repetidos.

Resultado: **57.983 conversas** e **331.496 mensagens** na Prata. Dessas conversas, 29.723 (51,26%) têm mais de um turno. A média é de 2,86 turnos por conversa, a mediana é 2 e o máximo é 55.

### Ouro: prefix caching

Foram montados **165.748 turnos**, um por requisição feita ao modelo.

| Medida | Valor |
|---|---|
| Tokens de prompt somados em todos os turnos | 163.810.641 |
| Tokens reaproveitáveis somados | 143.871.773 |
| Taxa de reaproveitamento no total | **87,83%** |
| Taxa nos turnos depois do primeiro (107.765 turnos) | **95,27%** |
| Fração média por turno seguinte | 92,92% |
| Fração mediana por turno seguinte | 97,56% |

Por número do turno:

| Turno | Requisições | Tokens médios do prompt | Taxa de tokens reaproveitáveis |
|---|---|---|---|
| 1 | 57.983 | 220,8 | 0,00% |
| 2 | 29.723 | 592,2 | 84,48% |
| 3 | 19.565 | 930,0 | 92,49% |
| 4 | 13.922 | 1.260,7 | 94,75% |
| 5 | 10.365 | 1.577,3 | 95,98% |
| 6 | 7.947 | 1.882,1 | 97,29% |
| 8 | 4.842 | 2.350,3 | 98,11% |
| 10 | 2.872 | 2.686,5 | 98,58% |
| 15 | 598 | 2.853,3 | 98,73% |

Por conversa, agrupando pelo número de turnos:

| Faixa de turnos | Conversas | Taxa de tokens reaproveitáveis |
|---|---|---|
| 1 | 28.260 | 0,00% |
| 2 a 3 | 15.801 | 72,26% |
| 4 a 6 | 7.723 | 89,82% |
| 7 a 10 | 4.060 | 95,78% |
| 11 ou mais | 2.139 | 97,80% |

Nas conversas com mais de um turno, a taxa média por conversa foi 84,91% e a mediana 91,46%.

O primeiro turno nunca tem prefixo, e quase metade das conversas tem um turno só. Mesmo assim, como os turnos seguintes têm prompts bem maiores, 87,83% de todos os tokens de prompt do shard já tinham sido processados antes na mesma conversa. O gráfico `resultados/prefixo_reaproveitavel_por_turno.png` mostra esse crescimento.

![Taxa de tokens reaproveitáveis por número do turno](resultados/prefixo_reaproveitavel_por_turno.png)

Essa taxa é um teto próximo do ganho real. O cache trabalha em blocos (o vLLM usa blocos de 16 tokens por padrão), tem tamanho limitado e pode perder entradas entre um turno e outro. O template de conversa também acrescenta tokens que não estão no dataset.

### MLflow: roteamento de modelos

O WildChat não diz se um prompt é simples ou complexo. O rótulo foi criado com uma regra explícita sobre o primeiro prompt de cada conversa. Um prompt é **complexo** se tiver sinal de código, ou 120 tokens ou mais, ou pedir raciocínio detalhado com pelo menos 40 tokens. Caso contrário, é **simples**.

Das 57.983 conversas, 42.314 ficaram como simples e 15.669 como complexas (27,02%). A divisão foi aleatória e estratificada, 75% treino e 25% teste, com semente 42: 43.487 no treino e 14.496 no teste.

Resultados no teste (experimento `wildchat_roteamento_modelos`):

| Modelo | F1-macro | F1 da classe complexo | Precisão (complexo) | Revocação (complexo) | Acurácia |
|---|---|---|---|---|---|
| estrutural_svd_hist_gradient_boosting | **0,9763** | 0,9653 | 0,9757 | 0,9551 | 0,9814 |
| tfidf_regressao_logistica | **0,9524** | 0,9296 | 0,9651 | 0,8966 | 0,9633 |
| baseline_maioria | 0,4219 | 0,0000 | 0,0000 | 0,0000 | 0,7298 |

As métricas medem quanto cada classificador reproduz a regra de rótulo, não uma avaliação humana de complexidade. Parte do rótulo vem de palavras-chave que o TF-IDF enxerga, o que ajuda a explicar valores tão altos. A contagem de tokens ficou fora das features, porque faz parte da regra.

Simulação de custo e latência com valores relativos hipotéticos (modelo maior: custo 1,0 e latência 1,0; modelo menor: custo 0,2 e latência 0,5):

| Cenário | Prompts no modelo menor | Custo relativo | Latência relativa | Economia de custo | Redução de latência | Complexos mandados ao menor |
|---|---|---|---|---|---|---|
| tudo no maior | 0,00% | 1,0000 | 1,0000 | 0,00% | 0,00% | 0 |
| roteador TF-IDF + regressão logística | 74,90% | 0,4008 | 0,6255 | **59,92%** | **37,45%** | 405 |
| roteador estrutural + SVD + HistGradientBoosting | 73,55% | 0,4116 | 0,6322 | **58,84%** | **36,78%** | 176 |
| regra perfeita | 72,98% | 0,4162 | 0,6351 | 58,38% | 36,49% | 0 |

Os dois roteadores ficam entre **58,8% e 59,9% de economia de custo** e entre **36,8% e 37,5% de redução de latência**. A regressão logística economiza um pouco mais porque manda mais prompts ao modelo menor, mas erra mais: 405 prompts complexos foram para o modelo menor, contra 176 do HistGradientBoosting. Os dois passam um pouco da regra perfeita em economia justamente por esses erros, que custam qualidade. Esses números valem para os custos hipotéticos da simulação, não para preços de um provedor.

Arquivos gerados: `resultados/mlflow_metricas_roteamento.csv`, `resultados/simulacao_roteamento.csv` e as três matrizes de confusão em PNG.

![Matriz de confusão da baseline da maioria](resultados/matriz_confusao_baseline_maioria.png)

![Matriz de confusão do TF-IDF com regressão logística](resultados/matriz_confusao_tfidf_regressao_logistica.png)

![Matriz de confusão do modelo estrutural com SVD e HistGradientBoosting](resultados/matriz_confusao_estrutural_svd_hist_gradient_boosting.png)

## Nota técnica: UDF comum no ambiente local

A contagem de tokens usa o `tiktoken` com o encoding `cl100k_base`, chamada de dentro do Spark por uma função Python (UDF). A primeira versão usava `pandas_udf`, que troca dados entre a JVM e o Python pelo Apache Arrow, e o worker Python morria com `EOFError`.

A causa estava na combinação de versões do ambiente local: **OpenJDK 21** (21.0.13) com **PySpark 3.5.5**. O Arrow 12, que vem com o PySpark 3.5, procura o construtor `DirectByteBuffer(long, int)`, que o Java 21 não tem mais. A JVM falhava ao montar o lote Arrow e fechava a conexão com o processo Python, que via o fim do arquivo.

A UDF Python comum não usa Arrow: ela serializa linha a linha. É mais lenta, mas funciona nesse ambiente. Por isso os notebooks 02 e 03 usam a UDF comum. No **Databricks Runtime** o `pandas_udf` roda normalmente, e a UDF comum também, então o mesmo notebook funciona nos dois lugares sem alteração.

Outros cuidados com o `tiktoken`: o encoding é carregado uma vez por processo Python, e `disallowed_special=()` evita erro quando uma mensagem contém textos como `<|endoftext|>`. Nos notebooks 02 e 03, se o `tiktoken` não estiver instalado (caso da Databricks), ele é instalado com `pip` na própria célula.

## Conceitos

### Prefix caching

Numa conversa, cada novo turno reenvia ao modelo todo o histórico: perguntas e respostas anteriores, mais a nova pergunta. Sem cache, o prefill recalcula a atenção de tudo isso a cada turno.

O prefix caching guarda o KV-cache de prefixos já processados e o reaproveita quando uma requisição nova começa com o mesmo prefixo. O vLLM divide o prompt em blocos e dá a cada bloco um hash que depende do conteúdo dele e dos blocos anteriores. O SGLang usa o RadixAttention, que guarda os KV-caches numa árvore de prefixos e procura o maior prefixo em comum.

Em conversa com vários turnos, o turno 2 começa com o turno 1 inteiro. Quase todo esse trecho pode vir do cache, e só a nova pergunta precisa de prefill novo. Quanto mais longa a conversa, maior a parte reaproveitável, como mostram as tabelas acima.

### Roteamento de modelos

Servir tudo no maior modelo custa mais e demora mais. Muitos prompts, porém, são simples. O roteamento coloca um classificador na frente dos servidores: prompts simples vão para um modelo menor e mais barato, e prompts complexos vão para o maior. É a ideia de sistemas como o RouteLLM.

O resultado depende de quantos prompts vão para o modelo menor e de quantos prompts complexos vão para ele por engano. O segundo número é o risco de qualidade, e por isso a simulação conta os complexos mandados ao modelo menor.

## Roteiro de estudo

1. **Notebook 01 (Bronze).** Veja o schema do Parquet, principalmente a coluna `conversation`, que é uma lista de mensagens. Confira as 59.855 conversas e a diferença para os 59.361 hashes distintos.
2. **Notebook 02 (Prata).** Acompanhe o `posexplode`, que transforma a lista em uma linha por mensagem, e a contagem de tokens com a UDF. Leia a nota sobre Arrow e Java 21. Depois veja as regras de remoção e as duas etapas de deduplicação por hash SHA-256.
3. **Notebook 03 (Ouro).** Entenda como o prompt e o prefixo de cada turno são montados a partir das posições das mensagens. Compare a taxa total (87,83%) com a taxa dos turnos seguintes (95,27%) e explique a diferença pelo peso do primeiro turno.
4. **Notebook 04 (MLflow).** Leia a regra de rótulo e por que a contagem de tokens não entra nas features. Compare os classificadores e a simulação, e discuta por que o roteador que economiza mais também manda mais prompts complexos ao modelo menor.
5. **Ligação com o Projeto 1.** O prefix caching reduz o prefill, e o roteamento reduz custo e latência. Os dois mexem nos mesmos recursos medidos no Projeto 1: computação de prefill e memória de KV-cache.

## Como rodar na Databricks Free Edition

Workspace: [https://dbc-cf6438af-8a27.cloud.databricks.com/?o=7474645050539953](https://dbc-cf6438af-8a27.cloud.databricks.com/?o=7474645050539953)

Na Databricks, os notebooks leem e gravam em `/Volumes/workspace/default/wildchat`.

1. Entre no workspace pelo link acima.
2. No menu lateral, abra **Catalog**. No catálogo `workspace`, schema `default`, crie um volume chamado `wildchat` (tipo gerenciado).
3. Dentro do volume, crie a pasta `data` e, dentro dela, `data/raw`. Crie também a pasta `resultados` na raiz do volume.
4. Envie `train-00000-of-00014.parquet` (cerca de 220 MB) para `data/raw`.
5. No menu lateral, abra **Workspace**, entre na sua pasta de usuário e importe os quatro notebooks de `notebooks/`.
6. Abra o notebook 01, conecte ao compute serverless e rode de cima para baixo. A primeira célula de código deve imprimir `Rodando na Databricks: True` e `BASE = /Volumes/workspace/default/wildchat`.
7. Rode os notebooks 02, 03 e 04 na mesma ordem. Nos notebooks 02 e 03, a célula que importa o `tiktoken` instala a biblioteca se ela não existir.
8. No notebook 04, o experimento fica em `/Users/<seu usuário>/wildchat_roteamento_modelos`. Os resultados também ficam em `/Volumes/workspace/default/wildchat/resultados`.

## Como rodar localmente

É preciso ter Python 3.10 ou mais novo e Java 17 ou 21 instalados.

```bash
git clone https://github.com/magnxor/wildchat-prefix-caching-databricks.git
cd wildchat-prefix-caching-databricks
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Baixe o arquivo `train-00000-of-00014.parquet` do [allenai/WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) e coloque-o em `data/raw/`. Os dados brutos, as tabelas Delta, o cache do tiktoken e o banco do MLflow não ficam neste repositório porque são grandes e podem ser gerados de novo.

Depois abra os notebooks com `.venv/bin/jupyter lab` e rode do 01 ao 04, nessa ordem. As tabelas Delta são gravadas em `data/delta/`, os gráficos e as métricas em `resultados/` e o experimento do MLflow em `mlflow.db` e `mlruns/`.

## Como verificar

Na pasta do repositório, depois de rodar os notebooks:

```bash
.venv/bin/python verificar.py
```

O script confere se os notebooks estão executados e com saída, se as tabelas Delta têm a contagem de linhas esperada, se os arquivos de `resultados/` e este README existem e se o MLflow tem exatamente uma run ativa por nome. Num clone recém-feito, as checagens das tabelas Delta e do MLflow falham até os notebooks serem executados, porque esses arquivos não são versionados.
