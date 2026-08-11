# D1--D17 traceability

| Decision | Lean owner | Retained evidence | Status |
|---|---|---|---|
| D1 | `data.py` adjusted-loss validation | exact mapping/data failure tests | implemented |
| D2 | `fit.py` per-language profiling; `report.py` macro reporting boundary | recovery/report tests | implemented |
| D3 | `fit.py` trajectory weights; `selection.py` whole folds | exact totals/fold tests | implemented |
| D4 | `data.py` realized `D_t` join | exact `D_t` test | implemented |
| D5 | `fit.py` C0/J0/JH and M0/M1/M2 kernels | hand calculations, nesting identities, analytic Jacobians, and recovery | implemented |
| D6 | `fit.py` shared outer parameters and language coefficients | recovery tests | implemented |
| D7 | `fit.py` validated projected problem and constraints | invalid-problem tests | implemented |
| D8 | `report.py` fit/prediction reporting boundary | execution/report smoke | implemented |
| D9 | `fit.py`; `campaign.py` frozen M0-OLS scale parent | analytic/zero-MAD and parent-rejection tests | implemented |
| D10 | `fit.py` variable projection and direct check | independent inner/direct equivalence | implemented |
| D11 | `fit.py`; `campaign.py` exact grids and executed warm/basin checks | indexing and audit-gate tests | implemented |
| D12 | `fit.py`; `campaign.py` signed bound-repeat gate | boundary/nonidentification audit tests | implemented |
| D13 | `fit.py`; `campaign.py` positive-decay bound-repeat gate | boundary/nonidentification audit tests | implemented |
| D14 | `fit.py` strict floor and positive A/B bounds | inner-solver tests | implemented |
| D15 | `selection.py`; `campaign.py`; `report.py` | folds, shared-union 10k bootstrap, and separate all-candidate lowest-loss report tests | implemented |
| D16 | `fit.py`; `selection.py`; `campaign.py`; `report.py` | exact resampling/all-data binding, deterministic nested 32/128/512/full tiers, escalation, repeat-boundary, and derived-prediction tests | implemented; execution deferred until candidate selection and all-data refit |
| D17 | `fit.py`; `campaign.py`; `report.py` literature forms | fixed Joint-MoE transform, identical-view lineage, nesting, planning, and separate-report tests | literature-form comparison implemented; analysis-choice sensitivities pending and finalization blocked |
| D17 supplement | `selection.py`; `campaign.py`; `report.py` | exact top-20% logical-compute split, three-wave fair-form planning, lineage/tamper rejection, and no-selection report test | implemented; execution deferred |

The executor has no lifecycle graph or distributed framework: one immutable
manifest, atomic task chunks, a strict reducer, and a concise report.
