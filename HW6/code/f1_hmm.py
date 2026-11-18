"""F1: HMM learning and decoding experiment (master seed 2522026)."""
import numpy as np, json, sys
sys.path.insert(0, '.')
from hw6_lib import (hmm_loglik, hmm_bw_train, hmm_viterbi, hmm_forward_backward,
                     hmm_best_permutation)

MASTER = 2522026
pi_t = np.array([0.5, 0.3, 0.2])
A_t = np.array([[0.94, 0.05, 0.01],
                [0.03, 0.93, 0.04],
                [0.02, 0.08, 0.90]])
B_t = np.array([[0.70, 0.20, 0.08, 0.02],
                [0.10, 0.65, 0.20, 0.05],
                [0.03, 0.12, 0.25, 0.60]])
K, M = 3, 4

def gen_dataset(rng):
    tr, va, te = [], [], []
    for n, bucket in [(40, tr), (20, va), (20, te)]:
        for _ in range(n):
            z = [rng.choice(K, p=pi_t)]
            for t in range(149):
                z.append(rng.choice(K, p=A_t[z[-1]]))
            x = [rng.choice(M, p=B_t[zi]) for zi in z]
            bucket.append((np.array(z), np.array(x)))
    return tr, va, te

def run_experiment(tr, va, te, rng, n_starts=5, tag=""):
    tr_x = [x for _, x in tr]
    va_x = [x for _, x in va]
    te_x = [x for _, x in te]
    results = []
    for s in range(n_starts):
        pi0 = rng.dirichlet(np.ones(K))
        A0 = np.array([rng.dirichlet(np.ones(K)) for _ in range(K)])
        B0 = np.array([rng.dirichlet(np.ones(M)) for _ in range(K)])
        pi, A, B, hist, niter = hmm_bw_train(tr_x, K, M, pi0, A0, B0,
                                             max_iter=100, tol=1e-6)
        llv = sum(hmm_loglik(pi, A, B, x) for x in va_x)
        results.append(dict(pi=pi, A=A, B=B, hist=hist, niter=niter,
                            val_ll=llv, init=dict(pi0=pi0, A0=A0, B0=B0)))
    best = max(results, key=lambda r: r['val_ll'])
    # learning curve figure data: training ll per iteration for each start
    # evaluation on test
    pi, A, B = best['pi'], best['A'], best['B']
    perm = hmm_best_permutation(B, B_t)
    out = {}
    def eval_model(pi, A, B, label, perm=None):
        nll, acc_v, acc_m, per_seq = [], [], [], []
        for z, x in te:
            nll.append(-hmm_loglik(pi, A, B, x) / len(x))
            pv, _, _ = hmm_viterbi(pi, A, B, x)
            g, _, _ = hmm_forward_backward(pi, A, B, x)
            pm = g.argmax(axis=1)
            if perm is not None:
                # perm: true label -> learned label; relabeling decoded paths
                # requires its inverse (learned -> true)
                inv = np.argsort(perm)
                pv = inv[pv]
                pm = inv[pm]
            acc_v.append(float(np.mean(pv == z)))
            acc_m.append(float(np.mean(pm == z)))
            per_seq.append((nll[-1], acc_v[-1], acc_m[-1]))
        return dict(nll=float(np.mean(nll)), nll_se=float(np.std(nll, ddof=1)/np.sqrt(len(nll))),
                    acc_v=float(np.mean(acc_v)), acc_m=float(np.mean(acc_m)),
                    acc_v_se=float(np.std(acc_v, ddof=1)/np.sqrt(len(acc_v))),
                    acc_m_se=float(np.std(acc_m, ddof=1)/np.sqrt(len(acc_m))), per_seq=per_seq)
    out['learned'] = eval_model(pi, A, B, 'learned')
    out['oracle'] = eval_model(pi_t, A_t, B_t, 'oracle')
    # decode with the learned model in its own labels, then relabel for scoring
    out['learned_aligned'] = eval_model(pi, A, B, 'learned_aligned', perm=perm)
    # aligned parameter errors (apply perm: learned label i -> true label perm[i])
    piL = pi[np.array(perm)]; AL = A[np.ix_(perm, perm)]; BL = B[np.array(perm)]
    out['perm'] = [int(p) for p in perm]
    out['err_pi'] = float(np.max(np.abs(piL - pi_t)))
    out['err_A'] = float(np.max(np.abs(AL - A_t)))
    out['err_B'] = float(np.max(np.abs(BL - B_t)))
    out['frob_A'] = float(np.linalg.norm(AL - A_t)); out['frob_B'] = float(np.linalg.norm(BL - B_t))
    out['nll_oracle_learned_gap'] = out['learned']['nll'] - out['oracle']['nll']
    out['curves'] = [r['hist'] for r in results]
    out['niters'] = [r['niter'] for r in results]
    out['val_lls'] = [r['val_ll'] for r in results]
    out['params'] = dict(pi=pi.tolist(), A=A.tolist(), B=B.tolist())
    return out

def main():
    # separate recorded streams: data generation vs EM initialization
    data_rng, init_rng = [np.random.default_rng(k)
                          for k in np.random.SeedSequence(MASTER).spawn(2)]
    all_out = []
    for j in range(5):
        tr, va, te = gen_dataset(data_rng)     # data stream
        res = run_experiment(tr, va, te, init_rng, tag=f"ds{j}")
        res['dataset'] = j
        all_out.append(res)
        la = res['learned_aligned']
        print(f"ds{j}: learned NLL/obs={res['learned']['nll']:.4f}+-{res['learned']['nll_se']:.4f} "
              f"oracle={res['oracle']['nll']:.4f} accV={la['acc_v']:.3f}+-{la['acc_v_se']:.3f} "
              f"accM={la['acc_m']:.3f}+-{la['acc_m_se']:.3f} (oracle {res['oracle']['acc_v']:.3f}/{res['oracle']['acc_m']:.3f}) "
              f"perm={res['perm']} errA={res['err_A']:.3f} errB={res['err_B']:.3f} niters={res['niters']}")
    # (d) five-sequence subset of dataset 0: replay both streams so the data
    # and the five EM starts are exactly those of dataset 0
    data_rng2, init_rng2 = [np.random.default_rng(k)
                            for k in np.random.SeedSequence(MASTER).spawn(2)]
    tr, va, te = gen_dataset(data_rng2)
    sub = run_experiment(tr[:5], va, te, init_rng2, tag="sub5")
    print(f"sub5: learned NLL/obs={sub['learned']['nll']:.4f}+-{sub['learned']['nll_se']:.4f} "
          f"spread val_ll={min(sub['val_lls']):.1f}..{max(sub['val_lls']):.1f}")
    full0 = all_out[0]
    print(f"full0 spread val_ll={min(full0['val_lls']):.1f}..{max(full0['val_lls']):.1f}")
    json.dump(dict(datasets=all_out, sub5=sub,
                   full0_spread=[min(full0['val_lls']), max(full0['val_lls'])]),
              open('../results/f1_results.json', 'w'), indent=1)
    np.savez('../fig_src/f1_curves.npz',
             curves=np.array([np.array(c) for c in all_out[0]['curves']], dtype=object),
             niters=all_out[0]['niters'])
    print("saved f1")

if __name__ == '__main__':
    import os
    os.makedirs('../results', exist_ok=True)
    os.makedirs('../fig_src', exist_ok=True)
    main()
