"""Native D-SPIN observed drug-condition distributions in held-out animals."""
from dispatch_tcdd_native import run


def adapt(source):
    old="ap.add_argument('--dataset',choices=['D055','D060'],required=True)"
    assert source.count(old)==1
    source=source.replace(old,"ap.add_argument('--dataset',required=True)")
    old="targets=panel['manifest']['test_target']"
    assert source.count(old)==1
    source=source.replace(old,"targets=panel['roles']['test']['labels']")
    return source


if __name__=='__main__':
    run('D-SPIN','dspin','dspin_native_trial.py',adapt,
        'Dispatch/input only: existing actual TCDD condition labels, no gene-KO label invention. Native D-SPIN supports chemical/signaling perturbations; unchanged ternary gene states, pseudolikelihood2000 epochs, inherited L1candidate2, native MCMC mixing20000/gap256 and training-only RNA decoder. Observed-condition distribution prediction in new animals, not unseen-gene intervention forecasting. Original strict total-time cap assertion retained.')
