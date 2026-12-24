"""Replay the global observational dynamics on training evidence only."""

from scipy.special import logsumexp
from structure import PARTS, np, Path, sys, here, save
from motion import learn
from tune import load


def check(t, r, part):
    g, _, _ = load(t / "base" / part)
    archive = np.load(r / part / "motion.npz")
    w, meta = learn(g, archive["src"], archive["obs"])
    np.testing.assert_allclose(w, archive["weights"], atol=1e-12)
    obs = archive["obs"][0]
    logprior = -np.log(4) * np.ones(4)
    total = err = 0.0
    for e, f in zip(obs, np.roll(obs, -1, axis=0)):
        pi = np.exp(logprior)
        logjoint = logprior + np.log(e)
        score = logsumexp(logjoint)
        logprior = logjoint - score
        total += score
        phi = lambda v: np.sqrt(pi) * (v / (pi @ v) - 1)
        response = phi(e) @ phi(f)
        err = max(err, abs((np.exp(logprior) @ f) / (pi @ f) - 1 - response))
    np.testing.assert_allclose(np.exp(logprior), w[1][0], atol=1e-11)
    closed = logsumexp(np.log(obs).sum(0)) - np.log(4)
    assert abs(total - closed) < 1e-9 and err < 1e-9
    print(part, len(obs), err)
    return dict(
        events=len(obs),
        max_response_error=float(err),
        prequential_bits=float(-total / np.log(2)),
        evidence_error=float(abs(closed - total)),
    )


if __name__ == "__main__":
    t, r = map(Path, sys.argv[1:3])
    save(here / "results/audit.json", {p: check(t, r, p) for p in PARTS})
