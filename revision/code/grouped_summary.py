import paths
import pandas as pd
R=paths.RES_S
M=pd.read_csv(R+"model_comparison_metrics.csv"); P=pd.read_csv(R+"model_comparison_paired.csv")
for w in ["pub","device"]:
    m=M[(M.scheme=="DOI-grouped")&(M.target=="PCE")&(M.weighting==w)][["label","R2","MAE","highPCE_bias","max_pred"]]
    print("== grouped",w); print(m.to_string(index=False))
    p=P[(P.scheme=="DOI-grouped")&(P.target=="PCE")&(P.weighting==w)&(P.metric.isin(["R2","MAE"]))]
    print(p[["label","metric","diff_vs_CatBoost","lo","hi"]].to_string(index=False))
