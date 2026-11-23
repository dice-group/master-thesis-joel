"""Evidence selection and independent checks; see the companion audit report."""
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
import argparse
parser=argparse.ArgumentParser(description='Summarize and independently verify a completed interaction audit.')
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--native',type=Path,default=Path('outputs/result1_native_mean_inferno_20260914/native_mean_learning_curves.csv'))
parser.add_argument('--savings',type=Path,default=Path('outputs/result1_savings_decomposition_20260914/savings_decomposition.csv'))
args=parser.parse_args()
p=args.output
c=pd.read_csv(p/'contrasts.csv.gz')
s=c.query("contrast=='EK' and low_E==1 and high_E==32 and low_K==12 and high_K==200 and summary=='log_mean' and (analysis=='ABCD' or analysis=='K12_to_K200') and (cohort=='common12' or cohort=='incumbent')")
s.to_csv(p/'headline_evidence.csv',index=False)
assert len(s)==36
assert not s.groupby(['regime','low_N'])['mean'].agg(lambda x:(x.min()<0) and (x.max()>0)).any()
base=c.query("method=='linear_log' and summary=='log_mean' and (analysis=='ABCD' or analysis=='common12_all_K')")
base.groupby(['regime','analysis','cohort','contrast'])['mean'].agg(cells='size',minimum='min',maximum='max',median='median',mean_absolute=lambda x:abs(x).mean(),positive=lambda x:(x>0).sum()).to_csv(p/'effect_inventory.csv')
# Independent identity checks using sealed-derived language losses, different pivot order.
l=pd.read_csv(p/'language_losses.csv.gz')
q=l.query("regime=='tokens' and analysis=='ABCD' and method=='linear_log' and summary=='log_mean' and K>=12")
langs=set(q.query('K==12').language)
z=q[q.language.isin(langs)].groupby(['ladder','E','K']).loss.mean()
checks=[]
for r in c.query("regime=='tokens' and analysis=='ABCD' and cohort=='common12' and method=='linear_log' and summary=='log_mean' and contrast=='NEK'").itertuples():
 a,b,e,h,k,j=r.low_N,r.high_N,int(r.low_E),int(r.high_E),int(r.low_K),int(r.high_K)
 # Breadth responses first, then expert changes, then size difference.
 def response(n,x):return z[n,x,j]-z[n,x,k]
 direct=(response(b,e)-response(b,h))-(response(a,e)-response(a,h))
 checks.append(abs(r.mean-direct))
assert len(checks)==108 and max(checks)<1e-12
old=pd.read_csv(args.native)
new=pd.read_csv(p/'native_observed.csv')
m=new.merge(old,on=['ladder','N_act','E','K','D_total'],validate='one_to_one')
err=float(abs(m.raw_nll-m.mean_loss).max());assert len(m)==400 and err<1e-12
savings_path=args.savings
a=pd.read_csv(savings_path)
slope=float(abs(a.selected_branch_loss_gap-a.effective_slope_nats_per_lnF*a.actual_log_compute_saved).max())
allocation=float(abs(a.actual_savings_percent-a.fixed_size_savings_percent-a.size_selection_added_savings_pp).max())
assert slope<1e-10 and allocation<1e-10 and len(a)==1836
receipt={'three_way_independent_checks':len(checks),'three_way_max_error':max(checks),'prior_native_mean_checks':len(m),'prior_native_mean_max_error':err,'savings_rows':len(a),'savings_slope_identity_error':slope,'savings_allocation_identity_error':allocation,'savings_input_sha256':hashlib.sha256(savings_path.read_bytes()).hexdigest(),'headline_interpolation_sign_checks':12}
receipt['summarizer_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(p/'supporting_checks.json').write_text(json.dumps(receipt,indent=2)+'\n')
ledger=[
 [1,'main_candidate','budget_cohort_size_boundary','headline_evidence.csv','JointMoE; ATLAS','Quantitative conditional grid result; no priority or mechanism proof'],
 [2,'main_candidate','signed_joint_capacity_response','contrasts.csv.gz','ATLAS; Chang; X-MOD','Positive and negative responses have precedent; new joint magnitudes'],
 [3,'supporting','loss_gain_to_compute_savings','../result1_savings_decomposition_20260914/savings_decomposition.csv','JointMoE; Parameters vs FLOPs','Measured multilingual allocation; identity itself is not novel'],
 ['', 'rejected','every_E_increase_improves_loss','observed_expert_gains.csv','','E16 to E32 negative in 7 of 100 native observed cells'],
 ['', 'rejected','more_K_always_increases_expert_gain','headline_evidence.csv','','590M common12 early total-budget counterexample'],
 ['', 'unresolved','explicit_E_dependent_K_exponent_required','../../docs/records/stage1_law_simplification_v1.md','','Requires matched richest-model ablation'],
 ['', 'unidentified','causal_language_count_or_specialization','../../docs/records/stage1_language_composition_analysis.md','','Composition duration sampling and optimization not independently varied']]
pd.DataFrame(ledger,columns=['rank','status','claim','evidence','nearest_prior','scope']).to_csv(p/'claim_ledger.csv',index=False)
print(json.dumps(receipt,indent=2))
