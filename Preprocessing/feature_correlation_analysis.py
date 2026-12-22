
def run():
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    from Utils import basic_functions as bf
    from Utils.config_loader import load_config
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform
    from sklearn.feature_selection import mutual_info_regression
    from math import ceil

    config = load_config()
    INPUT_FILE=config["paths"]["training_aggregated_cycles"]
    TRAINING_FILE=config["paths"]["classification_anomaly_label_only_truth"]
    PLOT_DIR_WITHOUT_TARGET=Path(config["plots"]["correlation_dir_without_target"])
    PLOT_DIR_WITHOUT_TARGET.mkdir(parents=True, exist_ok=True)
    PLOT_DIR_WITH_TARGET=Path(config["plots"]["correlation_dir_with_target"])
    PLOT_DIR_WITH_TARGET.mkdir(parents=True, exist_ok=True)
    ID_COLS = ["cycle_id", "start_time", "end_time"]   # never used as features
    TARGET_COL = "target"                         # used only if present
    HIGH_CORR_THR = 0.90      # pairs considered redundant
    NONLINEAR_GAP = 0.30      # |spearman| - |pearson| worth flagging
    VIF_WARN = 10
    TOP_SCATTER = 12
    COMPUTE_MI = True         # mutual information (slower, catches non-linear links)
    SUFFIXES = ["missing_ratio", "median", "range", "delta", "slope", "mean", "std", "min", "max", "auc"]
    
    def _short(name):
            for p in ["display_ssc_tlm_1_", "lcm_ssc_tlm_0_",
                    "acquisition_manager_tlm_", "pixel_"]:
                name = name.replace(p, "")
            return name


    def _split_name(col):
        """'..._cpu_temp_mean' -> ('..._cpu_temp', 'mean')"""
        for s in SUFFIXES:
            if col.endswith("_" + s):
                return col[: -(len(s) + 1)], s
        return col, None


    def _upper_pairs(corr):
        cols = corr.columns
        i, j = np.triu_indices(len(cols), k=1)
        return pd.DataFrame({"feat_a": cols[i], "feat_b": cols[j],
                            "corr": corr.values[i, j]})


    def _clustered_order(corr):
        dist = 1 - np.abs(corr.fillna(0).values)
        np.fill_diagonal(dist, 0)
        dist = (dist + dist.T) / 2
        Z = linkage(squareform(dist, checks=False), method="average")
        return corr.columns[leaves_list(Z)]


    def _plot_heat(ax, corr, title, annotate=False, fs=6):
        labels = [_short(c) for c in corr.columns]
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=fs)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=fs)
        ax.set_title(title, fontsize=9)
        if annotate:
            for r in range(corr.shape[0]):
                for c in range(corr.shape[1]):
                    v = corr.values[r, c]
                    if not np.isnan(v):
                        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6)
        return im


    def _save_heatmap(corr, title, path):
        size = max(8, len(corr) * 0.22)
        fig, ax = plt.subplots(figsize=(size, size), constrained_layout=True)
        im = _plot_heat(ax, corr, title, fs=5)
        fig.colorbar(im, ax=ax, shrink=0.6)
        fig.savefig(path, dpi=150)
        plt.close(fig)


    def _save_panels(panels, path, ncols=3):
        if not panels:
            return
        nrows = ceil(len(panels) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 5 * nrows),
                                squeeze=False, constrained_layout=True)
        for ax in axes.ravel():
            ax.axis("off")
        im = None
        for ax, (name, c) in zip(axes.ravel(), panels.items()):
            ax.axis("on")
            im = _plot_heat(ax, c, name, annotate=True, fs=7)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6)
        fig.savefig(path, dpi=130)
        plt.close(fig)


    def _save_barh(series, title, path, top=25):
        s = series.reindex(series.abs().sort_values(ascending=False).index).head(top)
        fig, ax = plt.subplots(figsize=(8, max(4, top * 0.28)), constrained_layout=True)
        ax.barh([_short(c) for c in s.index][::-1], s.values[::-1],
                color=["tab:red" if v < 0 else "tab:blue" for v in s.values[::-1]])
        ax.set_title(title)
        ax.axvline(0, color="k", lw=0.5)
        fig.savefig(path, dpi=150)
        plt.close(fig)


    def analyze_correlations(cycle_features, out_dir, target_col=TARGET_COL):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        df = (cycle_features.dropna()
            .sort_values("start_time")
            .reset_index(drop=True))

        exclude = set(ID_COLS) | {target_col}
        feats = [c for c in df.select_dtypes(include=[np.number]).columns
                if c not in exclude]
        const = [c for c in feats if df[c].nunique() <= 1]
        if const:
            print(f"\nConstant features removed ({len(const)}): {const}")
        feats = [c for c in feats if c not in const]
        has_target = target_col in df.columns
        print(f"\nCORRELATION ANALYSIS: {len(df)} cycles, {len(feats)} features, "
            f"target present: {has_target}")

        # 1) Pearson / Spearman + clustered heatmaps
        pear = df[feats].corr(method="pearson")
        spear = df[feats].corr(method="spearman")
        pear.to_csv(out / "corr_pearson.csv")
        spear.to_csv(out / "corr_spearman.csv")
        order = _clustered_order(spear)
        _save_heatmap(pear.loc[order, order], "Pearson (clustered)",
                    out / "heatmap_pearson.png")
        _save_heatmap(spear.loc[order, order], "Spearman (clustered)",
                    out / "heatmap_spearman.png")

        # 2) Redundant pairs and Pearson-vs-Spearman divergence
        p = _upper_pairs(pear).rename(columns={"corr": "pearson"})
        s = _upper_pairs(spear).rename(columns={"corr": "spearman"})
        pairs = p.merge(s, on=["feat_a", "feat_b"])
        pairs["abs_max"] = pairs[["pearson", "spearman"]].abs().max(axis=1)
        pairs["gap"] = pairs["spearman"].abs() - pairs["pearson"].abs()

        high = pairs[pairs["abs_max"] >= HIGH_CORR_THR].sort_values(
            "abs_max", ascending=False)
        high.to_csv(out / "pairs_high_corr.csv", index=False)
        nonlin = pairs[pairs["gap"].abs() >= NONLINEAR_GAP].sort_values(
            "gap", key=np.abs, ascending=False)
        nonlin.to_csv(out / "pairs_pearson_vs_spearman.csv", index=False)

        print(f"\nPairs with |corr| >= {HIGH_CORR_THR}: {len(high)}")
        print(high.head(15).to_string(index=False))
        print(f"\nPairs where Pearson and Spearman diverge (>= {NONLINEAR_GAP}): {len(nonlin)}")
        print("  gap > 0: monotonic non-linear relation | gap < 0: linear corr driven by outliers")
        print(nonlin.head(10).to_string(index=False))

        # 3) VIF (multicollinearity)
        vif = pd.Series(np.diag(np.linalg.pinv(df[feats].corr().values)),
                        index=feats, name="VIF").sort_values(ascending=False)
        vif.to_csv(out / "vif.csv")
        print(f"\nVIF > {VIF_WARN}: {(vif > VIF_WARN).sum()} of {len(vif)} features")
        print(vif.head(10).to_string())

        # 4) Within the same variable / across variables for the same statistic
        by_base, by_stat = {}, {}
        for c in feats:
            base, stat = _split_name(c)
            if stat is not None:
                by_base.setdefault(base, []).append(c)
                by_stat.setdefault(stat, []).append(c)
        within = {_short(b): spear.loc[cs, cs] for b, cs in by_base.items() if len(cs) >= 3}
        cross = {st: spear.loc[cs, cs] for st, cs in by_stat.items() if len(cs) >= 2}
        _save_panels(within, out / "panels_within_variable.png")
        _save_panels(cross, out / "panels_across_variables_same_stat.png")

        # 5) Temporal drift (Spearman vs cycle order)
        t = pd.Series(np.arange(len(df)), index=df.index)
        drift = df[feats].corrwith(t, method="spearman").sort_values(key=np.abs, ascending=False)
        drift.to_csv(out / "time_drift_spearman.csv", header=["spearman_vs_time"])
        _save_barh(drift, "Temporal drift (Spearman vs cycle order)", out / "time_drift.png")
        print("\nFeatures with the strongest temporal drift:")
        print(drift.head(8).round(3).to_string())

        # 6) Mutual information between features
        if COMPUTE_MI:
            print("\nComputing mutual information matrix...")
            X = df[feats].values
            mi = np.zeros((len(feats), len(feats)))
            for i in range(len(feats)):
                mi[i] = mutual_info_regression(X, X[:, i], random_state=0)
            mi = pd.DataFrame((mi + mi.T) / 2, index=feats, columns=feats)
            mi.to_csv(out / "mutual_info.csv")
            d = np.sqrt(np.outer(np.diag(mi), np.diag(mi)))
            mi_n = (mi / d).clip(0, 1)
            o = _clustered_order(mi_n)
            n = len(feats)
            fig, ax = plt.subplots(figsize=(max(8, n * 0.22),) * 2, constrained_layout=True)
            im = ax.imshow(mi_n.loc[o, o].values, cmap="viridis", vmin=0, vmax=1)
            ax.set_xticks(range(n)); ax.set_yticks(range(n))
            ax.set_xticklabels([_short(c) for c in o], rotation=90, fontsize=5)
            ax.set_yticklabels([_short(c) for c in o], fontsize=5)
            ax.set_title("Normalized mutual information")
            fig.colorbar(im, ax=ax, shrink=0.6)
            fig.savefig(out / "heatmap_mutual_info.png", dpi=150)
            plt.close(fig)

        # 7) Target (only once the anomaly percentage column exists)
        target_res = None
        if has_target:
            y = df[target_col]
            target_res = pd.DataFrame({
                "pearson": df[feats].corrwith(y, method="pearson"),
                "spearman": df[feats].corrwith(y, method="spearman"),
                "mutual_info": mutual_info_regression(df[feats].values, y.values,
                                                    random_state=0),
            }, index=feats)
            target_res["abs_spearman"] = target_res["spearman"].abs()
            target_res = target_res.sort_values("abs_spearman", ascending=False)
            target_res.to_csv(out / "target_correlation.csv")
            _save_barh(target_res["spearman"], f"Spearman with {target_col}",
                    out / "target_spearman.png")
            _save_barh(target_res["mutual_info"], f"Mutual information with {target_col}",
                    out / "target_mi.png")
            print(f"\nTop 15 features by correlation with {target_col}:")
            print(target_res.head(15).round(3).to_string())

        # 8) Greedy suggestion: keep the most informative, drop the redundant ones
        ranking = list(target_res.index) if target_res is not None else list(feats)
        kept, dropped = [], {}
        for f in ranking:
            hit = next((k for k in kept if abs(spear.loc[f, k]) >= HIGH_CORR_THR), None)
            if hit is None:
                kept.append(f)
            else:
                dropped[f] = hit
        pd.DataFrame({"dropped": list(dropped), "redundant_with": list(dropped.values())}
                    ).to_csv(out / "suggested_drops.csv", index=False)
        pd.Series(kept, name="kept").to_csv(out / "suggested_kept.csv", index=False)
        print(f"\nSuggestion (threshold {HIGH_CORR_THR}): keep {len(kept)}, drop {len(dropped)}")

        # 9) Scatter of the most correlated pairs
        top = pairs.sort_values("abs_max", ascending=False).head(TOP_SCATTER)
        if not top.empty:
            ncols = 4
            nrows = ceil(len(top) / ncols)
            fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows),
                                    squeeze=False, constrained_layout=True)
            for ax in axes.ravel():
                ax.axis("off")
            sc = None
            for ax, (_, r) in zip(axes.ravel(), top.iterrows()):
                ax.axis("on")
                sc = ax.scatter(df[r.feat_a], df[r.feat_b], s=6, alpha=0.6,
                                c=df[target_col] if has_target else None,
                                cmap="viridis" if has_target else None)
                ax.set_xlabel(_short(r.feat_a), fontsize=7)
                ax.set_ylabel(_short(r.feat_b), fontsize=7)
                ax.set_title(f"P={r.pearson:.2f}  S={r.spearman:.2f}", fontsize=8)
            if has_target:
                fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.5, label=target_col)
            fig.savefig(out / "scatter_top_pairs.png", dpi=130)
            plt.close(fig)

        print(f"\nCorrelation results saved in: {out}")

    # CORRELATION ANALYSIS
    cycle_features=bf.load_dataset(INPUT_FILE)
    analyze_correlations(cycle_features, PLOT_DIR_WITHOUT_TARGET)
    cycle_features_with_target=bf.load_dataset(TRAINING_FILE)
    analyze_correlations(cycle_features_with_target, PLOT_DIR_WITH_TARGET)
