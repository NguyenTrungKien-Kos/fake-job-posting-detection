"""Exploratory Data Analysis (EDA) for Fake Job Posting Detection."""

from pathlib import Path
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from wordcloud import STOPWORDS, WordCloud

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.unicode_minus"] = False


def clean_for_wordcloud(series: pd.Series) -> str:
    text = " ".join(series.fillna("").astype(str).tolist()).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def run_eda() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "fake_job_postings.csv"
    fig_dir = project_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    print(f"Dataset: {data_path}")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Duplicate postings (ignoring job_id): {df.drop(columns='job_id', errors='ignore').duplicated().sum()}")

    # 1. Missing values
    overview = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
        "n_unique": df.nunique(dropna=True),
    }).sort_values("missing_pct", ascending=False)
    print("\n=== 1. Missing Values (%) ===")
    print(overview[overview["missing_count"] > 0][["missing_count", "missing_pct"]])

    missing_nz = overview[overview["missing_count"] > 0]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(missing_nz.index[::-1], missing_nz["missing_pct"][::-1], color="#e07a5f")
    ax.set_xlabel("Ti le gia tri thieu (%)")
    ax.set_title("Ti le Missing Values theo tung cot", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 100)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1.2, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(fig_dir / "01_missing_values.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Target distribution
    counts = df["fraudulent"].value_counts().sort_index()
    pcts = (df["fraudulent"].value_counts(normalize=True).sort_index() * 100).round(2)
    print("\n=== 2. Target Distribution (fraudulent) ===")
    for k in counts.index:
        print(f"Label {k}: {counts[k]:,} ({pcts[k]:.2f}%)")

    labels = ["0 - Tin that (Real)", "1 - Tin gia (Fake)"]
    colors = ["#2a9d8f", "#e63946"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    bars = axes[0].bar(labels, counts.values, color=colors, width=0.5)
    axes[0].set_title("So luong tin tuyen dung theo nhan", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("So luong bai dang")
    for bar, pct in zip(bars, pcts.values):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + counts.max() * 0.015, f"{h:,}\n({pct:.2f}%)", ha="center", va="bottom")
    axes[0].set_ylim(0, counts.max() * 1.18)
    axes[1].pie(counts.values, labels=labels, autopct="%1.2f%%", startangle=90, colors=colors, explode=(0, 0.08))
    axes[1].set_title("Ti le mat can bang nhan (Imbalanced Data)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "02_target_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Binary flags vs fraud rate
    df_flags = df.copy()
    df_flags["missing_company_profile"] = df_flags["company_profile"].isna().astype(int)
    flag_specs = [
        ("missing_company_profile", "Thieu company_profile", {0: "Co mo ta (0)", 1: "Bi thieu (1)"}),
        ("has_company_logo", "Logo cong ty (has_company_logo)", {0: "Khong logo (0)", 1: "Co logo (1)"}),
        ("has_questions", "Cau hoi sang loc (has_questions)", {0: "Khong cau hoi (0)", 1: "Co cau hoi (1)"}),
        ("telecommuting", "Lam viec tu xa (telecommuting)", {0: "Tai cho (0)", 1: "Tu xa (1)"}),
    ]
    print("\n=== 3. Fraud Rate by Binary Flags ===")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (col, title, mapping) in zip(axes.flat, flag_specs):
        stats = df_flags.groupby(col)["fraudulent"].agg(total="count", fake_count="sum", fake_rate="mean").reset_index()
        stats["fake_pct"] = (stats["fake_rate"] * 100).round(2)
        stats["group"] = stats[col].map(mapping)
        for _, r in stats.iterrows():
            print(f"  {col}={int(r[col])} ({r['group']}): {int(r['fake_count'])}/{int(r['total'])} = {r['fake_pct']:.2f}%")
        bars = ax.bar(stats["group"], stats["fake_pct"], color=["#457b9d", "#e63946"], width=0.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Ti le tin gia (%)")
        ax.set_ylim(0, max(stats["fake_pct"].max() * 1.28, 5))
        for bar, (_, r) in zip(bars, stats.iterrows()):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}%\n({int(r['fake_count'])}/{int(r['total'])})", ha="center", va="bottom", fontsize=9)
    plt.suptitle("Ti le tin gia theo cac dac trung nhi phan / thieu thong tin", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(fig_dir / "03_binary_flags_fraud_rate.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Text lengths
    for col in ["description", "requirements"]:
        df[f"{col}_char_len"] = df[col].fillna("").str.len()
        df[f"{col}_word_count"] = df[col].fillna("").str.split().str.len()
    len_cols = ["description_char_len", "description_word_count", "requirements_char_len", "requirements_word_count"]
    print("\n=== 4. Text Length (mean / median) ===")
    print(df.groupby("fraudulent")[len_cols].agg(["mean", "median"]).round(1))

    plot_df = df.copy()
    plot_df["Label"] = plot_df["fraudulent"].map({0: "Real (0)", 1: "Fake (1)"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for idx, col in enumerate(["description_word_count", "requirements_word_count"]):
        cap = plot_df[col].quantile(0.98)
        sns.histplot(
            data=plot_df[plot_df[col] <= cap], x=col, hue="Label", stat="density",
            common_norm=False, bins=40, kde=True, palette={"Real (0)": "#2a9d8f", "Fake (1)": "#e63946"}, ax=axes[idx, 0]
        )
        axes[idx, 0].set_title(f"Phan phoi so tu: {col} (<= 98th pct)")
        sns.boxplot(
            data=plot_df, x="Label", y=col, palette={"Real (0)": "#2a9d8f", "Fake (1)": "#e63946"},
            showfliers=False, ax=axes[idx, 1]
        )
        axes[idx, 1].set_title(f"Boxplot so tu: {col}")
    plt.tight_layout()
    plt.savefig(fig_dir / "04_text_length_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Industry & required_experience
    ind_stats = (
        df.assign(industry=df["industry"].fillna("Unknown"))
        .groupby("industry")["fraudulent"]
        .agg(total="count", fake_count="sum", fake_rate="mean")
        .reset_index()
    )
    ind_stats["fake_pct"] = (ind_stats["fake_rate"] * 100).round(2)
    top_ind_rate = ind_stats[ind_stats["total"] >= 30].sort_values("fake_pct", ascending=False).head(10)
    print("\n=== 5a. Top 10 Industries by Fake Rate (n >= 30) ===")
    print(top_ind_rate[["industry", "total", "fake_count", "fake_pct"]].to_string(index=False))

    exp_stats = (
        df.assign(required_experience=df["required_experience"].fillna("Unknown"))
        .groupby("required_experience")["fraudulent"]
        .agg(total="count", fake_count="sum", fake_rate="mean")
        .reset_index()
        .sort_values("fake_rate", ascending=False)
    )
    exp_stats["fake_pct"] = (exp_stats["fake_rate"] * 100).round(2)
    print("\n=== 5b. Required Experience vs Fake Rate ===")
    print(exp_stats[["required_experience", "total", "fake_count", "fake_pct"]].to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.barplot(data=top_ind_rate, y="industry", x="fake_pct", color="#e76f51", ax=axes[0])
    axes[0].set_title("Top 10 nganh nghe co ti le tin gia cao nhat (n >= 30)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Ti le tin gia (%)")
    for p in axes[0].patches:
        w = p.get_width()
        axes[0].text(w + 0.4, p.get_y() + p.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5)
    if top_ind_rate.empty:
        axes[0].text(0.5, 0.5, "Không có ngành nào đủ 30 tin", ha="center", transform=axes[0].transAxes)
    else:
        axes[0].set_xlim(0, max(1, top_ind_rate["fake_pct"].max() * 1.18))

    sns.barplot(data=exp_stats, y="required_experience", x="fake_pct", color="#264653", ax=axes[1])
    axes[1].set_title("Ti le tin gia theo cap bac (required_experience)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Ti le tin gia (%)")
    for p in axes[1].patches:
        w = p.get_width()
        axes[1].text(w + 0.15, p.get_y() + p.get_height() / 2, f"{w:.2f}%", va="center", fontsize=8.5)
    axes[1].set_xlim(0, exp_stats["fake_pct"].max() * 1.2)
    plt.tight_layout()
    plt.savefig(fig_dir / "05_industry_and_experience.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 6. WordClouds
    combined = (
        df["title"].fillna("") + " "
        + df["company_profile"].fillna("") + " "
        + df["description"].fillna("") + " "
        + df["requirements"].fillna("")
    )
    extra_sw = set(STOPWORDS) | {"amp", "will", "work", "job", "position", "company", "team", "experience"}
    wc_real = WordCloud(width=900, height=500, background_color="white", stopwords=extra_sw, max_words=120, colormap="viridis", random_state=42).generate(clean_for_wordcloud(combined[df["fraudulent"] == 0]))
    wc_fake = WordCloud(width=900, height=500, background_color="white", stopwords=extra_sw, max_words=120, colormap="inferno", random_state=42).generate(clean_for_wordcloud(combined[df["fraudulent"] == 1]))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    axes[0].imshow(wc_real, interpolation="bilinear")
    axes[0].axis("off")
    axes[0].set_title("WordCloud - Tin tuyen dung THAT (Real)", fontsize=13, fontweight="bold", color="#2a9d8f")
    axes[1].imshow(wc_fake, interpolation="bilinear")
    axes[1].axis("off")
    axes[1].set_title("WordCloud - Tin tuyen dung GIA (Fake)", fontsize=13, fontweight="bold", color="#e63946")
    plt.tight_layout()
    plt.savefig(fig_dir / "06_wordcloud_real_vs_fake.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\n=== 6. Top 12 WordCloud Terms ===")
    print("Real:", list(wc_real.words_.keys())[:12])
    print("Fake:", list(wc_fake.words_.keys())[:12])
    print(f"\nSaved 6 figures to: {fig_dir}")


if __name__ == "__main__":
    run_eda()
