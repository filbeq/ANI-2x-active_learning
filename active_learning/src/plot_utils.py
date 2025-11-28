import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
import os
import pandas as pd

def energy_scatter(
        target_train=None,
        target_test=None,
        pred_train=None, 
        pred_test=None,
        labels_train=None,
        neg_bla_idx_train=None,
        only_neg_bla=False,
        save_path=''
        ):
    
    data = []
    if target_train is not None and pred_train is not None:
        data.append(('train', target_train, pred_train))
    if target_test is not None and pred_test is not None:
        data.append(('test', target_test, pred_test))

    if not data:
        raise ValueError('I cannot plot anything.')


    x_all = np.concatenate([d[1] for d in data])
    y_all = np.concatenate([d[2] for d in data])

    min_ax = min(np.min(x_all), np.min(y_all))
    max_ax = max(np.max(x_all), np.max(y_all))

    fig, axes = plt.subplots(
            1, len(data), figsize=(8*len(data)/2,4),
            sharex=True, sharey=True,
            constrained_layout=True
            )

    if len(data) == 1:
        axes = [axes]

    cmap = plt.get_cmap('rainbow')

    for i, (kind, x, y) in enumerate(data):
        
        ax = axes[i]

        ax.set_xlim(min_ax, max_ax)
        ax.set_ylim(min_ax, max_ax)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, linestyle=':', linewidth=0.7, alpha=0.7)
        ax.set_xlabel('Reference energy (kcal/mol)', fontsize=10)
        if i == 0:
            ax.set_ylabel('Predicted energy (kcal/mol)', fontsize=10)
        ax.set_title(kind.capitalize() + ' set', fontsize=13)

        ax.plot(
                [min_ax, max_ax], [min_ax, max_ax], 
                'k--', lw=1, 
                label='Perfect prediction'
                )
        
        if kind == 'train':
            if labels_train is not None:
                unique_lbl = np.unique(labels_train)
                n_rounds = len(unique_lbl)
                for lbl in unique_lbl:
                    mask = labels_train == lbl
                    
                    if n_rounds == 1:
                        color = cmap(0.0)
                    else:
                        color = cmap(lbl / (n_rounds - 1))
                    
                    if only_neg_bla == True:
                        alpha=0.02
                    else:
                        alpha=0.7

                    ax.scatter(
                            x[mask], y[mask], 
                            alpha=alpha, s=30, 
                            color=color, 
                            edgecolor='k', linewidth=0.3, 
                            label=f'Round {int(lbl)}',
                            rasterized=True
                            )
                    if neg_bla_idx_train is not None:
                        idx=neg_bla_idx_train
                        idx=idx[np.isin(idx, np.where(mask)[0])]
                        if len(idx) > 0:
                            ax.scatter(
                                    x[idx],y[idx],
                                    alpha=1.0,s=30,
                                    color=color,
                                    edgecolor='black', lw=1.5,
                                    label=f'Round {int(lbl)} (neg. bla)',
                                    rasterized=True
                                    )
                    
                ax.legend(loc='upper right',fontsize=7)
            else:
                ax.scatter(
                        x, y, 
                        alpha=0.7, s=30, 
                        color=cmap(0.0), 
                        edgecolor='k', linewidth=0.3, 
                        label=kind.capitalize() + 'set',
                        rasterized=True
                        )
        else:
            ax.scatter(
                x, y,
                alpha=0.7, s=30,
                color='orange',
                edgecolor='k', linewidth=0.3,
                label='Test set',
                rasterized=True
                )  

        r2   = r2_score(x,y)
        mae  = mean_absolute_error(x,y)
        rmse = root_mean_squared_error(x,y)

        text = (
                f"r$^2$ = {r2:.2f}\n"
                f"MAE = {mae:.2f} kcal/mol\n"
                f"({mae / np.std(x) * 100:.1f}% of target std)\n"
                f"RMSE = {rmse:.2f} kcal/mol"
                )

        ax.text(0.03, 0.97, text, transform=ax.transAxes,
                fontsize=10,verticalalignment='top', horizontalalignment='left',
                 bbox=dict(
                     boxstyle="round, pad=0.5",
                     facecolor='white',
                     alpha=0.8, 
                     edgecolor='gray'
                    )
                 )
    
    plt.savefig(f'{save_path}.pdf')

def learning_curve(rmse_train, rmse_test, udm, save_path):
    
    rounds = np.arange(0,len(rmse_train))
    colors = plt.get_cmap('rainbow')(np.linspace(0,1,2))
    
    if udm == 'energy':
        ylabel = r'RMSE (kcal $\cdot$ mol$^{-1}$)'
    elif udm == 'forces':
        ylabel = r'RMSE (kcal $\cdot$ mol$^{-1} \cdot$ Å$^{-1}$)'
    else:
        ylabel = 'RMSE'
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 4),
                             sharex=True,
                             constrained_layout=True)

    for ax, data, title, color in zip(axes, [rmse_train, rmse_test],
                                      ['Train', 'Test'], colors):
        ax.plot(rounds, data, marker='o', color=color)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel('Round number')
        ax.set_ylabel(ylabel if title == 'Train' else None)
        ax.grid(ls=':', alpha=0.6)


    plt.savefig(f'{save_path}.pdf')


def plot_forces_CO(target, prediction, total_rmse, save_path):

    fig, axes = plt.subplots(4, 12, figsize=(12*3,4*3), constrained_layout=True)

    fig.patch.set_linewidth(3)
    axes = axes.flatten()

    fig.suptitle(
        f'Total RMSE = {total_rmse:.3f} kcal·mol⁻¹·Å⁻¹',
        fontsize=20,
        fontweight='bold',
        color='darkred'
    )

    colors = plt.get_cmap('rainbow')(np.linspace(0,1,3))

    for i in range(0,42):
        x_min, x_max=np.min(target[:,i,:]), np.max(target[:,i,:])
        y_min, y_max=np.min(prediction[:,i,:]), np.max(prediction[:,i,:])
        min_ax, max_ax= np.min(np.array([x_min, y_min])),np.max(np.array([x_max, y_max]))

        axes[i].grid(True,ls=':',lw='0.8')

        axes[i].set_xlim(min_ax, max_ax)
        axes[i].set_ylim(min_ax, max_ax)

        ticks = axes[i].get_xticks()
        axes[i].set_xticks(ticks)
        axes[i].set_yticks(ticks)
        axes[i].set_xlabel(r'Target ($\text{kcal} \cdot \text{mol}^{-1} \mathrm{\AA}^{-1}$)')
        axes[i].set_ylabel(r'Prediction ($\text{kcal} \cdot \text{mol}^{-1} \mathrm{\AA}^{-1}$)')

        axes[i].set_title(f"xyz, Atom {i+1}", fontsize=8)
        axes[i].plot([0, 1], [0, 1], transform=axes[i].transAxes, color='k', ls='--')

        for j in range(0,3):
            axes[i].scatter(target[:,i,j],prediction[:,i,j],alpha=0.6,s=40,
                           rasterized=True, color=colors[j])

        rmse = root_mean_squared_error(target[:,i,:].reshape(-1,),prediction[:,i,:].reshape(-1,))

        text = (
            f'RMSE = {rmse:.3f}'
        )

        axes[i].text(0.98, 0.02, text, transform=axes[i].transAxes, fontsize=10,
                verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle="round,pad=0.3", edgecolor='black', facecolor='lightgray'))

        for spine in axes[i].spines.values():
            if i in {20, 41}:
                color = 'red'
            elif i > 41:
                color = 'blue'
            else:
                color = 'green'

            spine.set_linewidth(2)
            spine.set_color(color)
            axes[i].set_title(f'Atom {i+1}', color=color)

    for j in range(42, len(axes)):
        axes[j].axis('off')

    plt.savefig(f'{save_path}.pdf')

def plot_forces_H(target, prediction, total_rmse, save_path):

    fig, axes = plt.subplots(4, 14, figsize=(14*3,4*3), constrained_layout=True)

    fig.patch.set_linewidth(3)
    axes = axes.flatten()
    
    fig.suptitle(
        f'Total RMSE = {total_rmse:.3f} kcal·mol⁻¹·Å⁻¹',
        fontsize=20,
        fontweight='bold',
        color='darkred'
    ) 

    colors = plt.get_cmap('rainbow')(np.linspace(0,1,3))

    for i in range(0,56):
        x_min, x_max=np.min(target[:,i+42,:]), np.max(target[:,i+42,:])
        y_min, y_max=np.min(prediction[:,i+42,:]), np.max(prediction[:,i+42,:])
        min_ax, max_ax= np.min(np.array([x_min, y_min])),np.max(np.array([x_max, y_max]))

        axes[i].grid(True,ls=':',lw='0.8')
        axes[i].set_xlim(min_ax, max_ax)
        axes[i].set_ylim(min_ax, max_ax)

        ticks = axes[i].get_xticks()
        axes[i].set_xticks(ticks)
        axes[i].set_yticks(ticks)
        axes[i].set_xlabel(r'Target ($\text{kcal} \cdot \text{mol}^{-1} \mathrm{\AA}^{-1}$)')
        axes[i].set_ylabel(r'Prediction ($\text{kcal} \cdot \text{mol}^{-1} \mathrm{\AA}^{-1}$)')

        axes[i].set_title(f"xyz, Atom {i+1}", fontsize=8)
        axes[i].plot([0, 1], [0, 1], transform=axes[i].transAxes, color='k', ls='--')

        for j in range(0,3):
            axes[i].scatter(target[:,i+42,j],prediction[:,i+42,j],alpha=0.6,s=40,
                           rasterized=True, color=colors[j])

        rmse = root_mean_squared_error(target[:,i+42,:].reshape(-1,),prediction[:,i+42,:].reshape(-1,))

        text = (
            f'RMSE = {rmse:.3f}'
        )

        axes[i].text(0.98, 0.02, text, transform=axes[i].transAxes, fontsize=10,
                verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle="round,pad=0.3", edgecolor='black', facecolor='lightgray'))

        for spine in axes[i].spines.values():
            spine.set_linewidth(2)
            spine.set_color('blue')
            axes[i].set_title(f'Atom {i+42+1}', color='blue')

    for j in range(56, len(axes)):
        axes[j].axis('off')

    plt.savefig(f'{save_path}.pdf')


def plot_norms(df, norm_type):

    species_list = ['C', 'H', 'N', 'O']
    n_species    = len(species_list)
    n_layers     = 4

    if norm_type == 'w':
        title = 'Weight and Bias disp. norm'
    else:
        title = 'Gradient Norm'

    fig, axes = plt.subplots(
        n_species, n_layers,
        figsize=(16,10),
        sharex=True,
        constrained_layout=True
    )

    fig.suptitle(title, fontsize=16)

    for i_sp, sp in enumerate(species_list):
        for j_layer in range(n_layers):
            ax = axes[i_sp,j_layer]
            L  = j_layer + 1

            if norm_type == 'w':
                suffix_w, suffix_b = 'dw', 'db'
            elif norm_type == 'g':
                suffix_w, suffix_b = 'g', 'gb'
            else:
                raise ValueError(f"norm_type must be 'w' or 'g', got '{norm_type}' instead.")

            w_col = f"{sp}_L{L}_{suffix_w}"
            b_col = f"{sp}_L{L}_{suffix_b}"

            if w_col in df.columns:
                ax.plot(df["epoch"], df[w_col], label="weights", lw=1.8)
            if b_col in df.columns:
                ax.plot(df["epoch"], df[b_col], label="biases", lw=1.2, linestyle="--")

            # Etichette ordinate
            if i_sp == 0:
                ax.set_title(f"Layer {L}", fontsize=12)
            if j_layer == 0:
                ax.set_ylabel(sp, rotation=0, labelpad=20, fontsize=12)
            if i_sp == n_species - 1:
                ax.set_xlabel("Epoch")

            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8, loc="upper right")
    
    return fig


def plot_training_metrics(
        params_path,
        save_path,
        n_models=8,
        force_weight=None
        ):

    for model_idx in range(n_models):
        train_df = pd.read_csv(os.path.join(params_path, f'model{model_idx}_train_metrics.csv'))
        val_df   = pd.read_csv(os.path.join(params_path, f'model{model_idx}_val_metrics.csv'))
        
        fig, axes = plt.subplots(
                        3,1, 
                        figsize=(6,9),
                        sharex=True,
                        constrained_layout=True
                        )
        axes = axes.flatten()
        colors = plt.get_cmap('rainbow')(np.linspace(0,1,3))
        
        # MSE Plots
        metrics = [
            ("energy_mse", "Energy MSE", colors[0]),
            ("force_mse",  "Force MSE",  colors[1]),
            ("avg_mse",    "Avg MSE",    colors[2])
        ]

        for df, style, prefix in [(train_df,'-','Train'), (val_df,'--','Val')]:
            for col, label, c in metrics:
                if col not in df.columns:
                    continue
                y = df[col]
                if col == "avg_mse" and force_weight is not None:
                    y = y / (force_weight + 1)
                axes[0].plot(df['epoch'], y, style, color=c, label=f'{prefix} {label}')
        axes[0].set_ylabel('MSE Loss')

        # Learning rate
        if 'lr' in train_df.columns:
            axes[1].plot(train_df['epoch'], train_df['lr'], '--', label='Learning rate')
        axes[1].set_ylabel('L.R.')

        # Gradient norm
        if 'avg_total_norm' in train_df.columns:
            axes[2].plot(train_df["epoch"], train_df["avg_total_norm"], label="Avg gradient norm")
        axes[2].set_ylabel("Grad norm")

        # Styling
        for ax_idx, ax in enumerate(axes):
            ax.legend()
            ax.grid(ls=':', alpha=0.7)
            if ax_idx > 1:
                ax.set_xlabel('Epoch')
        
        # Save the metrics plot
        fig.savefig(os.path.join(save_path, f'model{model_idx}_metrics.pdf'))
        plt.close(fig)

        # Weight and bias displacement norms
        fig_w = plot_norms(df=train_df, norm_type='w')
        fig_w.savefig(os.path.join(save_path, f'model{model_idx}_w_norms.pdf'))
        plt.close(fig_w)

        # Gradient norms
        fig_g = plot_norms(df=train_df, norm_type='g')
        fig_g.savefig(os.path.join(save_path, f'model{model_idx}_g_norms.pdf'))
        plt.close(fig_g)




