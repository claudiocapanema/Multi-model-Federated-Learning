"""
Compara a evolução da acurácia de MultiFedAvg e das variantes MDH,
incluindo MultiFedAvg-MDH, MultiFedAvg-MDH-30, MultiFedAvg-MDH-50, MultiFedAvg-MDH-70 e MultiFedAvg-MDH-Decay.

Padrões dos CSVs:
    <dataset>_MultiFedAvg.csv
    <dataset>_MultiFedAvg-MDH_qmax<valor>.csv
    <dataset>_MultiFedAvg-MDH-30_qmax1.csv
    <dataset>_MultiFedAvg-MDH-50_qmax<valor>.csv
    <dataset>_MultiFedAvg-MDH-70_qmax1.csv
    <dataset>_MultiFedAvg-MDH-Decay_qmax1.csv

Execute a partir do diretório analysis:
    python multifedefficiency_mefl.py
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------------------
# Configuração das simulações
# ---------------------------------------------------------------------
EXPERIMENT_ID = ""
TOTAL_CLIENTS = 100
NUMBER_OF_ROUNDS = 100
FRACTION_FIT = 0.4
LOCAL_EPOCHS = 1
TRAIN_TEST = "test"

# Limite máximo do eixo Y dos gráficos de acurácia (ex.: 80). Use None para automático.
Y_AXIS_MAX = 70

# Datasets: comente uma linha inteira para não ler aquele dataset.
# Formato: (nome do dataset, alpha, modelo)
DATASET_CONFIGS = [
    ("MNIST",      0.1, "CNN"),
    ("EMNIST",     0.1, "CNN"),
    ("F-MNIST",    0.1, "CNN"),
    ("SVHN",       0.1, "CNN"),
    ("CIFAR10",    0.1, "CNN"),
    ("CINIC10",    0.1, "CNN"),
    ("ImageNet10", 0.1, "CNN"),
    ("WISDM-W",    0.1, "gru"),
    ("wikitext",   0.1, "lstm"),
    ("Foursquare", 0.1, "lstm"),
]
DATASETS = [item[0] for item in DATASET_CONFIGS]
ALPHAS = [item[1] for item in DATASET_CONFIGS]
MODELS = [item[2] for item in DATASET_CONFIGS]

# Resultados/soluções: comente cada linha que não deseja carregar.
# Formato: (estratégia, q_max, rótulo exibido). Use None sem q_max.
SOLUTION_SPECS = [
("MultiFedAvg-MDH-50", 1, "MultiFedAvg-MDH-50 (q_max=1)"),
("MultiFedAvg-MDH-70", 1, "MultiFedAvg-MDH-70 (q_max=1)"),
("MultiFedAvg-MDH", 7, "MultiFedAvg-MDH (q_max=7)"),
    ("MultiFedAvgRR", None, "MultiFedAvgRR"),
    ("MultiFedAvg", None, "MultiFedAvg"),

    # MultiFedAvg-MDH
    # ("MultiFedAvg-MDH", 1, "MultiFedAvg-MDH (q_max=1)"),
    # ("MultiFedAvg-MDH", 5, "MultiFedAvg-MDH (q_max=5)"),


    # MultiFedAvg-MDH-30: somente q_max=1
    # ("MultiFedAvg-MDH-30", 1, "MultiFedAvg-MDH-30 (q_max=1)"),

    # MultiFedAvg-MDH-50
    # ("MultiFedAvg-MDH-50", 5, "MultiFedAvg-MDH-50 (q_max=5)"),
    # ("MultiFedAvg-MDH-50", 7, "MultiFedAvg-MDH-50 (q_max=7)"),

    # MultiFedAvg-MDH-70: somente q_max=1


    # MultiFedAvg-MDH-Decay: somente q_max=1
    # ("MultiFedAvg-MDH-Decay", 1, "MultiFedAvg-MDH-Decay"),

    # Exemplos: comente/descomente para controlar a leitura
    # ("MultiFedAvgRR", None, "MultiFedAvgRR"),
    # ("MultiFedAvg-MDH", 5, "MultiFedAvg-MDH (q_max=5)"),
]
SOLUTION_LABELS = [spec[2] for spec in SOLUTION_SPECS]
_PRESENT_SOLUTIONS = set(SOLUTION_LABELS)


def build_results_path():
    """
    Diretório comum dos resultados.

    No projeto, q_max não cria uma pasta diferente. Ele é registrado
    no sufixo do nome dos CSVs de MultiFedAvg-MDH.
    """
    return (
        Path("../system/results")
        / f"experiment_id_{EXPERIMENT_ID}"
        / f"clients_{TOTAL_CLIENTS}"
        / f"alpha_{ALPHAS}"
        / str(DATASETS)
        / str(MODELS)
        / f"fc_{FRACTION_FIT}"
        / f"rounds_{NUMBER_OF_ROUNDS}"
        / f"epochs_{LOCAL_EPOCHS}"
        / TRAIN_TEST
    )


def build_csv_name(dataset, strategy, q_max):
    """Reproduz exatamente o padrão de nomes usado pelo servidor."""
    if strategy in (
        "MultiFedAvg-MDH",
        "MultiFedAvg-MDH-30",
        "MultiFedAvg-MDH-50",
        "MultiFedAvg-MDH-70",
        "MultiFedAvg-MDH-Decay",
    ):
        strategy_suffix = f"{strategy}_qmax{q_max}"
    else:
        strategy_suffix = strategy

    return f"{dataset}_{strategy_suffix}.csv"


def read_data():
    """
    Lê MultiFedAvg, MultiFedAvgRR e as variantes MDH.
    MDH e MDH-50 são lidos para cada q_max configurado.
    MDH-30, MDH-70 e MDH-Decay são lidos somente com q_max=1.

    Cada linha do DataFrame representa a acurácia de uma solução,
    dataset e rodada.
    """
    results_dir = build_results_path()
    frames = []
    missing_files = []
    required_columns = {"Round (t)", "Accuracy"}

    for strategy, q_max, solution_label in SOLUTION_SPECS:
        for dataset in DATASETS:
            csv_path = results_dir / build_csv_name(
                dataset=dataset,
                strategy=strategy,
                q_max=q_max,
            )

            if not csv_path.exists():
                missing_files.append((solution_label, dataset, csv_path))
                continue

            current = pd.read_csv(csv_path)

            missing_columns = required_columns - set(current.columns)
            if missing_columns:
                raise ValueError(
                    f"O arquivo {csv_path} não contém as colunas "
                    f"obrigatórias: {sorted(missing_columns)}. "
                    f"Colunas encontradas: {list(current.columns)}"
                )

            current = current.copy()
            current["Solution"] = solution_label
            current["Strategy"] = strategy
            current["q_max"] = q_max
            current["Dataset"] = dataset

            current["Round (t)"] = pd.to_numeric(
                current["Round (t)"], errors="coerce"
            )
            current["Accuracy"] = pd.to_numeric(
                current["Accuracy"], errors="coerce"
            )

            if current["Accuracy"].dropna().empty:
                raise ValueError(f"Coluna Accuracy vazia em {csv_path}")

            # Os CSVs do projeto normalmente armazenam Accuracy entre 0 e 1.
            if current["Accuracy"].max() <= 1.0:
                current["Accuracy (%)"] = current["Accuracy"] * 100
            else:
                current["Accuracy (%)"] = current["Accuracy"]

            current["Alpha"] = 0.1
            current["Fraction fit"] = FRACTION_FIT

            frames.append(current)

    if missing_files:
        print("\nArquivos de resultados não encontrados:")
        for solution_label, dataset, path in missing_files:
            print(f"  - {solution_label} | {dataset}: {path}")

    if not frames:
        raise FileNotFoundError(
            "Nenhum CSV de resultados foi encontrado. "
            f"Diretório esperado: {results_dir}"
        )

    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["Round (t)", "Accuracy (%)"])
    df["Round (t)"] = df["Round (t)"].astype(int)

    # Diagnóstico explícito: se MultiFedAvg não foi carregado, ele não poderá
    # aparecer nos gráficos. Isso normalmente indica CSV ausente ou nome diferente.
    loaded_solutions = set(df["Solution"].unique())
    print("\\nSoluções efetivamente carregadas:")
    for label in SOLUTION_LABELS:
        count = int((df["Solution"] == label).sum())
        print(f"  - {label}: {count} registros")

    if "MultiFedAvg" not in loaded_solutions:
        expected = [build_csv_name(dataset, "MultiFedAvg", None) for dataset in DATASETS]
        raise FileNotFoundError(
            "Nenhum resultado de MultiFedAvg foi carregado. "
            "Verifique se os CSVs seguem o padrão <dataset>_MultiFedAvg.csv "
            f"e estão em: {results_dir}. Exemplos esperados: {expected[:3]}"
        )

    present_solution_labels = [
        label for label in SOLUTION_LABELS if label in loaded_solutions
    ]

    solution_order = {
        label: index for index, label in enumerate(SOLUTION_LABELS)
    }
    df["_solution_order"] = df["Solution"].map(solution_order)
    df = (
        df.sort_values(
            ["Dataset", "_solution_order", "Round (t)"]
        )
        .drop(columns="_solution_order")
        .reset_index(drop=True)
    )

    global _PRESENT_SOLUTIONS
    _PRESENT_SOLUTIONS = set(df["Solution"].unique())

    return df


def build_palette():
    """Gera cores distintas e estáveis para todas as soluções."""
    present = [label for label in SOLUTION_LABELS if label in _PRESENT_SOLUTIONS]
    colors = sns.color_palette("tab10", n_colors=max(1, len(present)))
    return dict(zip(present, colors))


def create_accuracy_plot(df, output_dir, file_suffix):
    """Gera um painel com um gráfico por dataset."""
    sns.set_theme(style="whitegrid", context="notebook")

    ncols = 2
    nrows = (len(DATASETS) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(15, 4 * nrows),
        sharex=True,
    )
    axes = axes.flatten()
    palette = build_palette()
    legend_handles = None
    legend_labels = None

    for index, dataset in enumerate(DATASETS):
        ax = axes[index]
        data = df[df["Dataset"] == dataset]

        if data.empty:
            ax.set_title(f"{dataset} (sem resultados)")
            ax.set_axis_off()
            continue

        sns.lineplot(
            data=data,
            x="Round (t)",
            y="Accuracy (%)",
            hue="Solution",
            hue_order=[s for s in SOLUTION_LABELS if s in _PRESENT_SOLUTIONS],
            palette=palette,
            estimator="mean",
            errorbar=None,
            linewidth=1.8,
            ax=ax,
        )

        ax.set_title(dataset, fontsize=15)
        ax.set_xlabel("Round (t)", fontsize=13)
        ax.set_ylabel("Accuracy (%)", fontsize=13)
        ax.tick_params(axis="both", labelsize=12)
        ax.set_xlim(left=0, right=NUMBER_OF_ROUNDS)
        ax.set_ylim(0, Y_AXIS_MAX) if Y_AXIS_MAX is not None else ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)

        handles, labels = ax.get_legend_handles_labels()
        if handles and legend_handles is None:
            legend_handles, legend_labels = handles, labels

        legend = ax.get_legend()
        if legend is not None:
            legend.remove()

    for index in range(len(DATASETS), len(axes)):
        fig.delaxes(axes[index])

    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            title="Solution",
            loc="upper center",
            ncol=min(len(_PRESENT_SOLUTIONS), 4),
            bbox_to_anchor=(0.5, 1.01),
            fontsize=12,
            title_fontsize=13,
        )

    fig.suptitle(
        "Accuracy over rounds: MultiFedAvg, MultiFedAvgRR and MDH variants",
        fontsize=16,
        y=1.025,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])

    output_dir.mkdir(parents=True, exist_ok=True)
    base_name = "accuracy_by_dataset"
    png_path = output_dir / f"{base_name}.png"
    svg_path = output_dir / f"{base_name}.svg"

    fig.savefig(png_path, bbox_inches="tight", dpi=400)
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    print(f"\nGráfico por dataset PNG: {png_path}")
    print(f"Gráfico por dataset SVG: {svg_path}")


def create_general_accuracy_plot(df, output_dir, file_suffix):
    """
    Gera a média geral por rodada para cada solução.

    Primeiro calcula a média de cada combinação dataset/solução/rodada;
    depois calcula a média entre datasets, dando o mesmo peso a cada dataset.
    """
    sns.set_theme(style="whitegrid", context="notebook")

    per_dataset = (
        df.groupby(
            ["Solution", "Dataset", "Round (t)"],
            as_index=False,
        )["Accuracy (%)"]
        .mean()
    )

    general_df = (
        per_dataset.groupby(
            ["Solution", "Round (t)"],
            as_index=False,
        )
        .agg(
            **{
                "Accuracy mean (%)": ("Accuracy (%)", "mean"),
                "Number of datasets": ("Dataset", "nunique"),
            }
        )
    )

    solution_order = {
        label: index for index, label in enumerate(SOLUTION_LABELS)
    }
    general_df["_solution_order"] = general_df["Solution"].map(solution_order)
    general_df = (
        general_df.sort_values(["_solution_order", "Round (t)"])
        .drop(columns="_solution_order")
        .reset_index(drop=True)
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    palette = build_palette()

    sns.lineplot(
        data=general_df,
        x="Round (t)",
        y="Accuracy mean (%)",
        hue="Solution",
        hue_order=[s for s in SOLUTION_LABELS if s in _PRESENT_SOLUTIONS],
        palette=palette,
        estimator=None,
        linewidth=2.2,
        ax=ax,
    )

    ax.set_title("Overall mean accuracy per round", fontsize=17)
    ax.set_xlabel("Round (t)", fontsize=15)
    ax.set_ylabel("Mean accuracy (%)", fontsize=15)
    ax.tick_params(axis="both", labelsize=13)
    ax.set_xlim(left=0, right=NUMBER_OF_ROUNDS)
    ax.set_ylim(0, Y_AXIS_MAX) if Y_AXIS_MAX is not None else ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Solution", fontsize=13, title_fontsize=14)
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    base_name = "mean_accuracy_by_round"
    png_path = output_dir / f"{base_name}.png"
    svg_path = output_dir / f"{base_name}.svg"
    csv_path = output_dir / "mean_accuracy_by_round.csv"

    fig.savefig(png_path, bbox_inches="tight", dpi=400)
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    general_df.drop(columns="_solution_order", errors="ignore").to_csv(
        csv_path, index=False
    )

    print(f"\nGráfico geral PNG: {png_path}")
    print(f"Gráfico geral SVG: {svg_path}")
    print(f"DataFrame das médias gerais: {csv_path}")

    return general_df


def create_overall_solution_bar_plot(df, output_dir, file_suffix):
    """
    Compara a acurácia média de cada solução em dois períodos:
    rodadas 1-49 e rodadas 50 em diante.

    Primeiro calcula a média das rodadas dentro de cada dataset;
    depois calcula a média entre datasets, atribuindo o mesmo peso
    a cada dataset/modelo.
    """
    sns.set_theme(style="whitegrid", context="notebook")

    period_df = df.copy()
    period_df["Period"] = pd.cut(
        period_df["Round (t)"],
        bins=[-float("inf"), 49, float("inf")],
        labels=["Rounds 1-49", "Rounds 50+"],
    )

    # Média por dataset, solução e período; depois média entre datasets.
    per_dataset = (
        period_df.groupby(
            ["Solution", "Dataset", "Period"],
            observed=True,
            as_index=False,
        )["Accuracy (%)"]
        .mean()
        .rename(columns={"Accuracy (%)": "Dataset mean accuracy (%)"})
    )

    overall_df = (
        per_dataset.groupby(
            ["Solution", "Period"],
            observed=True,
            as_index=False,
        )
        .agg(
            **{
                "Accuracy mean (%)": ("Dataset mean accuracy (%)", "mean"),
                "Number of datasets": ("Dataset", "nunique"),
            }
        )
    )

    solution_order = {
        label: i for i, label in enumerate(SOLUTION_LABELS)
    }
    overall_df["_order"] = overall_df["Solution"].map(solution_order)
    overall_df = overall_df.sort_values(
        ["_order", "Period"]
    ).reset_index(drop=True)

    pivot_df = overall_df.pivot(
        index="Solution",
        columns="Period",
        values="Accuracy mean (%)",
    ).reindex([s for s in SOLUTION_LABELS if s in _PRESENT_SOLUTIONS])

    fig, ax = plt.subplots(
        figsize=(max(11, 1.8 * len(pivot_df)), 6)
    )

    x = list(range(len(pivot_df)))
    width = 0.36
    period_colors = {
        "Rounds 1-49": "#4C72B0",
        "Rounds 50+": "#DD8452",
    }

    bars_before = ax.bar(
        [position - width / 2 for position in x],
        pivot_df["Rounds 1-49"],
        width,
        label="Rounds 1-49",
        color=period_colors["Rounds 1-49"],
    )
    bars_after = ax.bar(
        [position + width / 2 for position in x],
        pivot_df["Rounds 50+"],
        width,
        label="Rounds 50+",
        color=period_colors["Rounds 50+"],
    )

    ax.bar_label(bars_before, fmt="%.2f%%", padding=4, fontsize=12)
    ax.bar_label(bars_after, fmt="%.2f%%", padding=4, fontsize=12)

    ax.set_title(
        "Mean accuracy by solution and training period",
        fontsize=17,
    )
    ax.set_xlabel("Solution", fontsize=15)
    ax.set_ylabel("Mean accuracy (%)", fontsize=15)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot_df.index, rotation=35, ha="right")
    ax.tick_params(axis="both", labelsize=12)
    if Y_AXIS_MAX is not None:
        ax.set_ylim(0, Y_AXIS_MAX)
    else:
        ax.set_ylim(
            0,
            min(
                105,
                max(100, float(pivot_df.max().max()) + 8),
            ),
        )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Period", fontsize=13, title_fontsize=14)
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    base_name = "mean_accuracy_by_solution"
    png_path = output_dir / f"{base_name}.png"
    svg_path = output_dir / f"{base_name}.svg"
    csv_path = output_dir / f"{base_name}.csv"

    fig.savefig(png_path, bbox_inches="tight", dpi=400)
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    overall_df.drop(columns="_order", errors="ignore").to_csv(
        csv_path, index=False
    )

    print(f"\\nGráfico de barras por período PNG: {png_path}")
    print(f"Gráfico de barras por período SVG: {svg_path}")
    print(f"DataFrame das médias por período: {csv_path}")

    return overall_df


def main():
    df = read_data()

    # Mantém o mesmo padrão de pastas utilizado anteriormente.
    output_dir = Path("plots/MEFL/multifedavg_vs_mdh_vs_rr")

    # Deriva o sufixo dos q_max realmente habilitados em SOLUTION_SPECS.
    # Assim, não depende de MDH_Q_MAX_VALUES, que não existe na configuração
    # personalizada baseada em linhas comentáveis.
    configured_qmax_values = sorted({
        q_max
        for strategy, q_max, _ in SOLUTION_SPECS
        if q_max is not None
    })
    qmax_suffix = "_".join(str(value) for value in configured_qmax_values)

    configured_strategies = {
        strategy for strategy, _, _ in SOLUTION_SPECS
    }
    strategy_suffix = "_vs_".join(
        name.lower().replace("-", "")
        for name in [
            "MultiFedAvg",
            "MultiFedAvgRR",
            "MultiFedAvg-MDH",
            "MultiFedAvg-MDH-30",
            "MultiFedAvg-MDH-50",
            "MultiFedAvg-MDH-70",
            "MultiFedAvg-MDH-Decay",
        ]
        if name in configured_strategies
    )
    file_suffix = f"{strategy_suffix}_qmax_{qmax_suffix}"

    dataframe_path = (
        output_dir / "accuracy_data.csv"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(dataframe_path, index=False)

    print("\nDataFrame gerado:")
    print(
        df[
            [
                "Dataset",
                "Solution",
                "Strategy",
                "q_max",
                "Round (t)",
                "Accuracy (%)",
            ]
        ].to_string(index=False)
    )

    print("\nQuantidade de registros por dataset e solução:")
    print(
        df.groupby(["Dataset", "Solution"])
        .size()
        .unstack(fill_value=0)
        .to_string()
    )

    print(f"\nDataFrame salvo em: {dataframe_path}")

    create_accuracy_plot(df, output_dir, file_suffix)
    general_df = create_general_accuracy_plot(
        df, output_dir, file_suffix
    )

    print("\nMédias gerais por rodada:")
    print(general_df.to_string(index=False))

    overall_solution_df = create_overall_solution_bar_plot(
        df, output_dir, file_suffix
    )

    print("\\nAcurácia média geral por solução (todos os datasets/modelos):")
    print(overall_solution_df.to_string(index=False))


if __name__ == "__main__":
    main()