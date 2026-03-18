"""
Visualization utilities for ALW-GBA PINN — all paper figures.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from typing import Dict, List, Optional

plt.rcParams.update({
    "font.family":"DejaVu Serif","font.size":13,
    "axes.titlesize":14,"axes.labelsize":13,
    "xtick.labelsize":12,"ytick.labelsize":12,
    "legend.fontsize":11,"figure.dpi":150,
    "lines.linewidth":2.0,
    "axes.spines.top":False,"axes.spines.right":False,
})

COLORS = {"fixed":"#4878CF","alw":"#FF8C00","gba":"#2CA02C","alw_gba":"#D62728",
          "lr_anneal":"#9467BD","gradnorm":"#E377C2","relobralo":"#8C564B","cfd":"#17BECF"}
LABELS = {"fixed":"Fixed (λ_BC=10)","alw":"ALW","gba":"GBA","alw_gba":"ALW-GBA (α=1.0)",
          "lr_anneal":"LR-Anneal","gradnorm":"GradNorm","relobralo":"ReLoBRaLo","cfd":"CFD"}
ALL_METHODS = ["fixed","alw","gba","lr_anneal","gradnorm","relobralo","alw_gba"]

def _save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)

def plot_loss_convergence(histories, out_path, title="Total loss convergence",
                          loss_key="loss_total", ylabel="Total Loss"):
    fig, ax = plt.subplots(figsize=(10,4.5))
    for m, h in histories.items():
        lw = 2.5 if m=="alw_gba" else 1.8
        ax.semilogy(h["epoch"],h[loss_key],color=COLORS.get(m,"gray"),
                    label=LABELS.get(m,m),linewidth=lw)
    ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(ncol=min(3,len(histories)),framealpha=0.9)
    ax.set_xlim(left=0)
    ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())
    ax.grid(True,which="both",ls="--",alpha=0.3)
    fig.tight_layout(); _save(fig,out_path)

def plot_weight_evolution(history, out_path, title="Adaptive weight evolution (ALW-GBA, α=1.0)"):
    fig, ax = plt.subplots(figsize=(10,4.0))
    styles = {"lambda_bc":("#D62728","λ_BC",2.0),"lambda_pde":("#4878CF","λ_PDE",1.6),
              "lambda_ic":("#2CA02C","λ_IC",1.6)}
    for k,(c,lbl,lw) in styles.items():
        if k in history:
            ax.plot(history["epoch"],history[k],color=c,label=lbl,linewidth=lw)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Adaptive Weight λ"); ax.set_title(title)
    ax.legend(framealpha=0.9); ax.set_xlim(left=0); ax.set_ylim(0,1)
    ax.grid(True,ls="--",alpha=0.3); fig.tight_layout(); _save(fig,out_path)

def plot_bc_mse_evolution(histories, out_path, title="Boundary condition MSE evolution"):
    plot_loss_convergence(histories,out_path,title=title,loss_key="loss_bc",ylabel="BC MSE")

def plot_lift_coefficient(cl_data, t_array, out_path,
                          title="Lift coefficient evolution (t ∈ [100,200])"):
    fig, ax = plt.subplots(figsize=(12,4.0))
    for m, cl in cl_data.items():
        lw=2.5 if m=="alw_gba" else 1.5; ls="-" if m!="cfd" else "--"
        ax.plot(t_array,cl,color=COLORS.get(m,"gray"),
                label=LABELS.get(m,m),linewidth=lw,linestyle=ls)
    ax.set_xlabel("Time t (s)"); ax.set_ylabel("Lift Coefficient $C_L$"); ax.set_title(title)
    ax.legend(ncol=3,framealpha=0.9); ax.axhline(0,color="gray",lw=0.8,ls=":")
    ax.grid(True,ls="--",alpha=0.25); fig.tight_layout(); _save(fig,out_path)

def plot_cost_vs_accuracy(results, out_path, title="Cost vs. accuracy"):
    fig, ax = plt.subplots(figsize=(8,5.5))
    for m, res in results.items():
        xv=res.get("train_time_min",0); yv=res.get("bc_mse",0)
        ax.scatter(xv,yv*1e3,s=140 if m=="alw_gba" else 90,
                   color=COLORS.get(m,"gray"),zorder=5,edgecolors="white",linewidths=0.8)
        ax.annotate(LABELS.get(m,m),(xv,yv*1e3),
                    xytext=(xv+0.5,yv*1e3+0.03),fontsize=10,color=COLORS.get(m,"gray"))
    ax.set_xlabel("Training time (min)"); ax.set_ylabel("Final BC MSE (×10⁻³)")
    ax.set_title(title); ax.grid(True,ls="--",alpha=0.3); fig.tight_layout(); _save(fig,out_path)

def plot_alpha_sensitivity(alpha_results, out_path,
                           title="Sensitivity to α"):
    alphas=sorted(alpha_results.keys())
    bc=[alpha_results[a]["bc_mse"]*1e3 for a in alphas]
    st=[alpha_results[a]["strouhal"] for a in alphas]
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(11,4.5))
    ax1.plot(alphas,bc,"o-",color="#D62728",lw=2.0,ms=7)
    ax1.axvline(1.0,color="gray",ls="--",lw=1.2,label="α=1.0")
    ax1.set_xscale("log"); ax1.set_xlabel("α"); ax1.set_ylabel("BC MSE (×10⁻³)")
    ax1.set_title("BC MSE vs. α"); ax1.legend(); ax1.grid(True,ls="--",alpha=0.3)
    ax2.plot(alphas,st,"s-",color="#4878CF",lw=2.0,ms=7)
    ax2.axhline(0.165,color="#17BECF",ls="--",lw=1.5,label="CFD (0.165)")
    ax2.axvline(1.0,color="gray",ls="--",lw=1.2,label="α=1.0")
    ax2.set_xscale("log"); ax2.set_xlabel("α"); ax2.set_ylabel("Strouhal Number")
    ax2.set_title("Strouhal vs. α"); ax2.legend(); ax2.grid(True,ls="--",alpha=0.3)
    fig.suptitle(title,fontsize=14); fig.tight_layout(); _save(fig,out_path)

def plot_overfitting_analysis(train_hist, val_hist, method, out_path):
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,(key,lbl) in zip(axes,[("loss_total","Total Loss"),("loss_bc","BC MSE")]):
        ax.semilogy(train_hist["epoch"],train_hist[key],
                    color=COLORS.get(method,"#D62728"),lw=2.0,label="Train")
        if key in val_hist:
            ax.semilogy(train_hist["epoch"],val_hist[key],
                        color=COLORS.get(method,"#D62728"),lw=1.6,ls="--",label="Validation")
        ax.set_xlabel("Epoch"); ax.set_ylabel(lbl)
        ax.set_title(f"{LABELS.get(method,method)} — {lbl}")
        ax.legend(); ax.grid(True,which="both",ls="--",alpha=0.3)
        ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())
    fig.suptitle("Overfitting analysis",fontsize=14)
    fig.tight_layout(); _save(fig,out_path)

def generate_all_figures(results_dir, figures_dir):
    histories={}
    for m in ALL_METHODS:
        p=os.path.join(results_dir,f"history_{m}.json")
        if os.path.exists(p):
            with open(p) as f: histories[m]=json.load(f)
    if not histories:
        print("No history files found."); return
    os.makedirs(figures_dir,exist_ok=True)
    plot_loss_convergence(histories,os.path.join(figures_dir,"loss_convergence.pdf"))
    if "alw_gba" in histories:
        plot_weight_evolution(histories["alw_gba"],
                              os.path.join(figures_dir,"weight_evolution.pdf"))
    plot_bc_mse_evolution(histories,os.path.join(figures_dir,"bc_mse_evolution.pdf"))
    print(f"Figures written to {figures_dir}/")
