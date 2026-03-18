#!/usr/bin/env python3
"""Evaluate a saved PINN checkpoint.
Usage: python scripts/evaluate.py --checkpoint results/cylinder/alw_gba/model_best.pt --problem cylinder --plot
"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(__file__),".."))
import argparse,json,torch
from src.model import PINN
from src.metrics import compute_metrics

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--problem",default="cylinder",choices=["cylinder","burgers","lid_cavity"])
    p.add_argument("--plot",action="store_true")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=p.parse_args()

    ckpt=torch.load(args.checkpoint,map_location=args.device)
    cfg={"cylinder":dict(n_input=3,n_output=3),"burgers":dict(n_input=2,n_output=2),
         "lid_cavity":dict(n_input=2,n_output=3)}[args.problem]
    model=PINN(**cfg,n_hidden=100,n_layers=3)
    model.load_state_dict(ckpt["state_dict"]); model.to(args.device).eval()
    print(f"Checkpoint loaded: epoch {ckpt.get('epoch','?')}")

    metrics=compute_metrics(model,args.problem,args.device)
    print("Metrics:",metrics)
    out_dir=os.path.dirname(args.checkpoint)
    with open(os.path.join(out_dir,"eval_metrics.json"),"w") as f: json.dump(metrics,f,indent=2)
    if args.plot:
        from src.visualization import generate_all_figures
        generate_all_figures(out_dir,os.path.join(out_dir,"figures"))

if __name__=="__main__": main()
