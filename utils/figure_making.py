# -*- coding: utf-8 -*-
"""
Created on Tue Nov 25 12:53:54 2025

@author: Jeyoon Lee

significance star
add_sig_bar
_clean_nan
jitter_scatter
create_suplot_axes
longitudinal_plot

"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
from scipy import stats
from itertools import combinations
import copy
 
def significance_star(p):
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    else:
        return 'n.s.'
    
def add_sig_bar(ax, x1, x2, y, p_val, h=0.5, lw = 1.0):
    ax.plot([x1, x1, x2, x2],
            [y, y+h, y+h, y],
            color = 'k', 
            linewidth = lw)
    sig_val = significance_star(p_val)
    if sig_val == 'n.s.':        
        ax.text((x1 + x2)/2, y+h, 
                significance_star(p_val),
                ha = 'center',
                va = 'bottom')
    else: 
        ax.text((x1 + x2)/2, y+h*0.8, 
                significance_star(p_val),
                ha = 'center',
                va = 'bottom')

def _clean_nan(data_list):
    for li in range(len(data_list)):
        data_list[li] = np.array(data_list[li])[~np.isnan(data_list[li])]
    return data_list

def jitter_scatter(ax, positions, data_list, jitter_scale=0.05,
                   seed=99, s=18, alpha=0.7, edgecolor='k', linewidths=0.4,
                   **kwargs):

    rng = np.random.default_rng(seed)

    for xi, vals in zip(positions, data_list):
        vals = np.asarray(vals)
        vals = vals[~np.isnan(vals)]

        if len(vals) == 0:
            continue

        jitter_x = rng.normal(loc=xi, scale=jitter_scale, size=len(vals))

        ax.scatter(
            jitter_x, vals,
            s=s, alpha=alpha,
            edgecolor=edgecolor,
            linewidths=linewidths,
            **kwargs)
    return ax

def create_subplot_axes(n_plots, n_rows, n_cols, figsize=(12,8), layout='constrained'):
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=figsize,
                             layout=layout)
    axes = axes.ravel()
    
    for ax in axes:
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)

    for extra in range(n_plots, len(axes)):
        axes[extra].set_visible(False)
        
    return fig, axes

def add_sig_bar_axes(ax, x1, x2, y_ax, p_val,
                     sig_bar_h, sig_lw, 
                     sig_text_pad):
    """Draw sig bar using axes coords for y (prevents ylim expansion)."""
    trans = transforms.blended_transform_factory(ax.transData, ax.transAxes)
    y0 = y_ax
    y1 = y_ax + sig_bar_h

    ax.plot([x1, x1, x2, x2],
            [y0, y1, y1, y0],
            transform=trans, color="k", lw=sig_lw, clip_on=False)

    ax.text((x1 + x2) / 2, y1 + sig_text_pad, significance_star(p_val),
            transform=trans, ha="center", va="bottom", clip_on=False)

def longitudinal_plot(ax, data, title="", y_label="", 
                      x_labels=None, y_start = None, positions = None,
                      color='#c7d6eb', plot_type='box', stat_test=False, 
                      plot_jitter = False, 
                      sig_lw = 1.0,
                      sig_line_h = 4,
                      sig_star_h = 0.1,
                      compare_list: list|None = None,
                      **kwargs):
    """
    TODO: 나중에 더 상세히 적기
    
    compare_list: Paired t-test를 할 조합 리스트
     e.g. [(0, 1), (0,1), (0,2), (1,2), ...]
    tuple 내에는 반드시 int, index여야 함.
    """
    x_n = len(data)
    if positions is None:
        positions = np.arange(x_n)

    if x_labels is None:
        x_labels = [f"stage {i+1}"for i in range(x_n)]
    else: 
        assert len(x_labels) == x_n, \
            f"x_labels length must be {x_n}."
    
    if isinstance(color, list):
        if len(color) == 1:
            color = color * x_n
        else:
            assert len(color) == x_n, \
                f"color list length must be 1 or {x_n}."
    else:
        color = [color] * x_n
    
    clean_data = copy.deepcopy(data)
    clean_data =_clean_nan(clean_data)
    if plot_type == 'box':

        parts = ax.boxplot(
            clean_data,
            positions = positions,
            widths =0.25,
            patch_artist = True,
            showfliers = False,
            **kwargs
            )
        for idx, patch in enumerate(parts['boxes']):
            patch.set_facecolor(color[idx])
            patch.set_alpha(0.8)
    
    elif plot_type == 'violin':
        
        parts = ax.violinplot(
            clean_data,
            positions=positions,
            showmeans = False,
            showmedians = False,
            showextrema = False,
            **kwargs
            )
        for idx, pc in enumerate(parts['bodies']):
            pc.set_facecolor(color[idx])
            pc.set_alpha(0.8)
    
    ax.set_xticks(positions)
    ax.set_xticklabels(x_labels)
    ax.set_title(title)
    ax.set_ylabel(y_label)
    ax.grid(True, linestyle='--', alpha=0.3)
    
    if stat_test is not False:
        if compare_list is None:
            test_list = list(combinations(np.arange(x_n), 2))  
        else:
            test_list = compare_list
        if y_start is None:
           ymax = max([np.nanmax(d) if len(d) > 0 else 0 for d in data])
           y_start = ymax + sig_line_h
        
        for i, (idx1, idx2) in enumerate(test_list):
            tg1, tg2 = np.array(data[idx1]), np.array(data[idx2])
            mask = ~np.isnan(tg1) & ~np.isnan(tg2)
            tg1_clean = tg1[mask]
            tg2_clean = tg2[mask]
            if len(tg1_clean) < 2 or len(tg2_clean) < 2:
                continue
            if stat_test == 'paired_ttest':
                assert len(tg1)== len(tg2), "the data length should be the same for running a paired t-test."
                t_stat, p_val = stats.ttest_rel(tg1_clean, tg2_clean)
            elif stat_test == 'ind_ttest':
                t_stat, p_val = stats.ttest_ind(tg1_clean, tg2_clean)
             
            y = y_start + i*sig_line_h
            add_sig_bar(ax, idx1, idx2, y, p_val, h=sig_star_h, lw = sig_lw)
            
    if plot_jitter is True:
        ax = jitter_scatter(ax,
                            positions=positions,
                            data_list=data,
                            jitter_scale=0.05)  
    return ax

def compare_base_plot(ax, data, h=0.4, title="", y_label="", 
                      x_labels=None, y_start = None, positions = None,
                      color='#c7d6eb', plot_type='box', stat_test=False, 
                      baseline = 0.0, plot_jitter = False, **kwargs): #TODO: 나중에 제거
    x_n = len(data)
    if positions is None:
        positions = np.arange(x_n)

    if x_labels is None:
        x_labels = [f"stage {i+1}"for i in range(x_n)]
    else: 
        assert len(x_labels) == x_n, \
            f"x_labels length must be {x_n}."
    
    if isinstance(color, list):
        if len(color) == 1:
            color = color * x_n
        else:
            assert len(color) == x_n, \
                f"color list length must be 1 or {x_n}."
    else:
        color = [color] * x_n
    
    clean_data = copy.deepcopy(data)
    clean_data =_clean_nan(clean_data)
    
    if plot_type == 'box':

        parts = ax.boxplot(
            clean_data,
            positions = positions,
            widths = 0.25,
            patch_artist = True,
            showfliers = False,
            **kwargs
            )
        for idx, patch in enumerate(parts['boxes']):
            patch.set_facecolor(color[idx])
            patch.set_alpha(0.8)
    
    elif plot_type == 'violin':
        
        parts = ax.violinplot(
            clean_data,
            positions=positions,
            showmeans = False,
            showmedians = False,
            showextrema = False,
            **kwargs
            )
        for idx, pc in enumerate(parts['bodies']):
            pc.set_facecolor(color[idx])
            pc.set_alpha(0.8)
    
    ax.set_xticks(positions)
    ax.set_xticklabels(x_labels)
    ax.set_title(title)
    ax.set_ylabel(y_label)
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # whether the valuse are different from the baseline (1-sample t-test)
    if not stat_test is False:
        if y_start is None:
            ymax = max(np.nanmax(li) if len(li) > 0 else 0 for li in data)
            y_start = ymax + 0.8       
        assert isinstance(baseline, (int, float)), \
            f"baseline should be an integer or float for {stat_test}"
        for j, (xi, vals) in enumerate(zip(positions, data)):
            vals = np.asarray(vals)
            vals = vals[~np.isnan(vals)]
            if len(vals) < 3:
                continue
            t_stat, p_val = stats.ttest_1samp(vals, baseline)
            y = y_start + j * h * 0.0
            ax.text(xi, y, significance_star(p_val),
                    ha='center', va='bottom', fontsize=10)

    if plot_jitter is True:
        ax = jitter_scatter(ax,
                            positions=positions,
                            data_list=data,
                            jitter_scale=0.05)  
        
    return ax