#!/usr/bin/env python3
"""Train ALW-GBA PINN on 2D steady Burgers equation.
Usage: python scripts/train_burgers.py --method alw_gba
"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(__file__),".."))
import argparse,yaml,json,torch
from src.model import PINN
from src.losses import BurgersLoss
from src.sampling import BurgersSampler
from src.trainer import Trainer
from src.metrics import compute_metrics

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--config",  default="configs/burgers.yaml")
    p.add_argument("--method",  default="alw_gba",
        choices=["fixed","alw","gba","alw_gba","lr_anneal","gradnorm","relobralo"])
    p.add_argument("--alpha",   type=float, default=1.0)
    p.add_argument("--n_epochs",type=int,   default=20000)
    p.add_argument("--lr",      type=float, default=0.01)
    p.add_argument("--seed",    type=int,   default=42)
    p.add_argument("--device",  default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save_dir",default="results/burgers")
    return p.parse_args()

def main():
    args=parse_args()
    cfg=yaml.safe_load(open(args.config)) if os.path.exists(args.config) else {}
    save_dir=os.path.join(args.save_dir,args.method)
    domain_bounds={"x":(0.,1.),"y":(0.,1.)}
    model=PINN(n_input=2,n_output=2,n_hidden=100,n_layers=3,
               domain_bounds=domain_bounds,seed=args.seed)
    loss_fn=BurgersLoss(nu=0.01)
    sampler=BurgersSampler(n_pde=10000,n_bc=1000,seed=args.seed)
    trainer=Trainer(model=model,loss_fn=loss_fn,sampler=sampler,
                    method=args.method,alpha=args.alpha,lr=args.lr,
                    n_epochs=args.n_epochs,device=args.device,
                    save_dir=save_dir,val_split=0.1,seed=args.seed)
    trainer.train()
    metrics=compute_metrics(model,problem="burgers",device=args.device)
    print("\nFinal metrics:", metrics)
    os.makedirs(save_dir,exist_ok=True)
    with open(os.path.join(save_dir,"metrics.json"),"w") as f: json.dump(metrics,f,indent=2)

if __name__=="__main__": main()
