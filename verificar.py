#!/usr/bin/env python3
"""Verifica se o Projeto 2 (WildChat: prefix caching e roteamento) está completo.

Uso:
    ../.venv/bin/python verificar.py      (de dentro da pasta do projeto)
    .venv/bin/python 02-wildchat-prefix-caching-routing/verificar.py (da raiz)

Confere notebooks (executados, com saída e sem erro), tabelas Delta (legíveis e
com a contagem de linhas esperada), arquivos de resultados/, README e runs do
MLflow (exatamente 1 run ativa por nome). Sai com código 0 se tudo passar.
"""
import json
import sqlite3
import sys
from pathlib import Path

PROJETO = Path(__file__).resolve().parent

NOTEBOOKS = [
    "01_bronze_ingestao_wildchat.ipynb",
    "02_prata_limpeza_deduplicacao_turnos.ipynb",
    "03_ouro_prefix_caching_analise.ipynb",
    "04_mlflow_model_routing.ipynb"
]

TABELAS = {
    "bronze_wildchat": 59855,
    "prata_conversas": 57983,
    "prata_mensagens": 331496,
    "ouro_turnos_prefixo": 165748,
    "ouro_prefixo_por_conversa": 57983
}

RESULTADOS = [
    "prefixo_reaproveitavel_por_turno.png",
    "matriz_confusao_baseline_maioria.png",
    "matriz_confusao_tfidf_regressao_logistica.png",
    "matriz_confusao_estrutural_svd_hist_gradient_boosting.png",
    "mlflow_metricas_roteamento.csv",
    "simulacao_roteamento.csv"
]

EXPERIMENTO = "wildchat_roteamento_modelos"
RUNS_ESPERADAS = ["baseline_maioria","tfidf_regressao_logistica","estrutural_svd_hist_gradient_boosting","comparacao_e_simulacao"]

resultados_check = []


def registrar(ok, descricao, detalhe=""):
    resultados_check.append(ok)
    marca = "OK   " if ok else "FALHA"
    print(f"[{marca}] {descricao}" + (f" | {detalhe}" if detalhe else ""))


def verificar_notebooks():
    try:
        import nbformat
    except ImportError:
        registrar(False, "nbformat disponível", "rode com o Python do .venv")
        return
    for nome in NOTEBOOKS:
        caminho = PROJETO / "notebooks" / nome
        if not caminho.exists():
            registrar(False, f"notebook {nome}", "arquivo não encontrado")
            continue
        try:
            nb = nbformat.read(caminho, as_version=4)
        except Exception as e:
            registrar(False, f"notebook {nome}", f"não foi possível ler: {e}")
            continue
        codigo = [c for c in nb.cells if c.cell_type == "code"]
        sem_execucao = sum(1 for c in codigo if c.execution_count is None)
        sem_saida = sum(1 for c in codigo if not c.outputs)
        erros = sum(1 for c in codigo for o in c.outputs if o.output_type == "error")
        ok = bool(codigo) and sem_execucao == 0 and sem_saida == 0 and erros == 0
        registrar(
            ok,
            f"notebook {nome}",
            f"{len(codigo)} células de código, {len(codigo) - sem_saida} com saída, "
            f"{sem_execucao} sem execução, {erros} com erro",
        )


def arquivos_ativos_delta(tabela):
    """Lê o _delta_log e devolve os arquivos Parquet que fazem parte da versão atual."""
    ativos = {}
    for log in sorted((tabela / "_delta_log").glob("*.json")):
        with open(log, encoding="utf-8") as f:
            for linha in f:
                acao = json.loads(linha)
                if "add" in acao:
                    ativos[acao["add"]["path"]] = True
                if "remove" in acao:
                    ativos.pop(acao["remove"]["path"], None)
    return list(ativos)


def verificar_tabelas():
    try:
        import pyarrow.parquet as pq
    except ImportError:
        registrar(False, "pyarrow disponível", "rode com o Python do .venv")
        return
    for nome, esperado in TABELAS.items():
        tabela = PROJETO / "data" / "delta" / nome
        if not (tabela / "_delta_log").is_dir():
            registrar(False, f"tabela Delta {nome}", "pasta _delta_log não encontrada")
            continue
        try:
            ativos = arquivos_ativos_delta(tabela)
            if not ativos:
                registrar(False, f"tabela Delta {nome}", "nenhum arquivo ativo no log")
                continue
            linhas = 0
            for rel in ativos:
                linhas += pq.ParquetFile(tabela / rel).metadata.num_rows
        except Exception as e:
            registrar(False, f"tabela Delta {nome}", f"erro de leitura: {e}")
            continue
        ok = linhas == esperado
        lidas = f"{linhas:,}".replace(",", ".")
        esp = f"{esperado:,}".replace(",", ".")
        registrar(ok, f"tabela Delta {nome}", f"{lidas} linhas lidas (esperado {esp})")


def verificar_resultados():
    for nome in RESULTADOS:
        caminho = PROJETO / "resultados" / nome
        ok = caminho.is_file() and caminho.stat().st_size > 0
        registrar(ok, f"resultados/{nome}", "" if ok else "ausente ou vazio")


def verificar_readme():
    caminho = PROJETO / "README.md"
    ok = caminho.is_file() and caminho.stat().st_size > 500
    registrar(ok, "README.md", "" if ok else "ausente ou muito curto")


def verificar_mlflow():
    banco = PROJETO / "mlflow.db"
    if not banco.is_file():
        registrar(False, "mlflow.db", "arquivo não encontrado")
        return
    try:
        con = sqlite3.connect(f"file:{banco}?mode=ro", uri=True)
        linhas = con.execute(
            "SELECT r.name, COUNT(*) FROM runs r JOIN experiments e ON r.experiment_id = e.experiment_id "
            "WHERE e.name = ? AND r.lifecycle_stage = 'active' GROUP BY r.name",
            (EXPERIMENTO,),
        ).fetchall()
        con.close()
    except Exception as e:
        registrar(False, "mlflow.db", f"erro de leitura: {e}")
        return
    contagem = dict(linhas)
    ok = contagem == {n: 1 for n in RUNS_ESPERADAS}
    detalhe = ", ".join(f"{k}={v}" for k, v in sorted(contagem.items())) or "nenhuma run"
    registrar(ok, f"MLflow: 1 run por nome em {EXPERIMENTO}", detalhe)


def main():
    print(f"== {PROJETO.name} ==")
    verificar_notebooks()
    verificar_tabelas()
    verificar_resultados()
    verificar_readme()
    verificar_mlflow()
    total = len(resultados_check)
    passou = sum(resultados_check)
    print(f"Resultado: {passou}/{total} verificações aprovadas" + (" (100%)" if passou == total else ""))
    return 0 if passou == total else 1


if __name__ == "__main__":
    sys.exit(main())
