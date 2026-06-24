# FleetSentinel

**Model-drift monitoring across a fleet of deployed sites.**

A contamination detector trained in the lab is deployed to 200 factories. Each
site has its own camera, lighting and ageing optics, so its input distribution
slowly drifts away from the data the model was trained on — and accuracy decays
**silently**, because in production there are no labels to measure it against.

FleetSentinel watches every site's input distribution in the detector's
**embedding space**, scores drift with **PSI / KL / MMD**, raises an alert before
quality is missed, and — critically — is validated to show that **drift predicts
the (unobservable) accuracy drop**.

## The core idea

You can't measure deployed accuracy without labels. But you *can* measure how far
each site's inputs have moved from the training distribution. FleetSentinel's job
is to prove that this label-free drift signal is a reliable proxy for accuracy
loss, so an alert actually means "this site is silently degrading — investigate".

## Drift metrics

Measured on the detector's penultimate embeddings (where the model actually
"sees"), not raw pixels:

- **PSI** (Population Stability Index) — the production-standard drift metric on a
  reduced signal. In a confident detector's tight embedding space it behaves as a
  sensitive binary tripwire.
- **KL divergence** — histogram KL on the same signal.
- **MMD** (Maximum Mean Discrepancy, RBF kernel, median-heuristic bandwidth) — a
  proper *multivariate* two-sample statistic. It is the smoother **graded** drift
  signal here and drives the alert status.

The monitor reduces embeddings to their top principal components and averages PSI
across them, so multivariate shifts aren't missed by a single 1-D projection.

## Project layout

```
fleetsentinel/
  config.py            typed YAML config
  drift.py             PSI, KL, MMD (RBF), status bands
  monitor.py           DriftMonitor: fit reference -> score batches (serialisable)
  fleet.py             FleetSimulator: 200 sites, per-site drift + true accuracy
  models/detector.py   CNN detector with embed() for drift
  train_detector.py    train detector + fit the reference monitor
  evaluate.py          drift-vs-accuracy correlation + alarm precision/recall
  serve.py             FastAPI: /ingest /fleet /recalibrate /health
  data/                reference + drifted-site image generators
scripts/               generate_reference, run_fleet
tests/                 drift / monitor / API tests
configs/               default, demo (fast CPU), smoke (tiny)
```

## Quickstart

```bash
make install
make data        # clean reference corpus
make train       # train detector + fit the reference DriftMonitor
make fleet       # simulate 200 sites + per-site drift report
make eval        # drift-vs-accuracy correlation + alarm metrics
make serve       # FastAPI on :8002
make test        # unit + API tests
make smoke       # whole pipeline on a tiny CPU config
```

### Serving

```
POST /ingest/{site_id}      zip of a site's images -> drift report + contamination rate
GET  /fleet                 fleet status roll-up
POST /recalibrate/{site_id} acknowledge a drifting site (queue retrain / adaptation)
GET  /health
```

```bash
make serve
python examples/request_example.py 0.6   # ingest a drifted window
```

## Results

Full **200-factory** fleet, `configs/demo.yaml` (48px, CPU). Reproduce:
`make data && make train && make eval`.

### Drift predicts silent accuracy decay — without labels

| status  | sites | mean accuracy |
|---------|------:|--------------:|
| healthy |    77 |     **1.000** |
| watch   |    40 |         0.972 |
| drift   |    83 |     **0.841** |

```
Spearman(drift, accuracy):  PSI = -0.82    MMD = -0.82
```

Accuracy falls monotonically as drift status worsens, and both drift scores are
**strongly negatively correlated** with true accuracy across the fleet. The
monitor never sees a label — it infers degradation purely from embedding drift.

### Alarm quality (vs sites truly below 80% accuracy)

```
drift alarm:  precision = 0.27   recall = 0.96   (tp=22, fp=1→fn, +40 in 'watch')
```

The alarm catches **96%** of sites that have fallen below the accuracy floor. The
lower precision is by design: most "false positives" are sites that *are* drifting
and losing accuracy, just not yet across the 80% line — exactly the early warning
you want from a fleet monitor. Tune `degraded_accuracy` and the MMD bands to trade
recall for precision per your SLA.

## Design decisions & honest limitations

- **Synthetic fleet.** `data/synthetic.py` renders clean reference images and
  per-site drifted streams (contrast loss, colour cast, vignette, blur, noise
  scaled by a per-site severity). On real data you point the monitor at real
  embeddings; the metrics, monitor and API are unchanged.
- **Why MMD drives the alert.** PSI is the industry-standard term and is reported,
  but on a confident detector's tight embedding cluster it saturates into a binary
  tripwire. MMD stays graded, so it's the better status signal — a deliberate,
  documented choice rather than a default.
- **Recalibration** is stubbed as an acknowledgement that queues a retrain or a
  domain-adaptation pass (see the companion FieldBridge project, which actually
  performs that lab↔field adaptation). Closing the loop automatically is the next
  step.
- **Next:** windowed/streaming drift with time-decay, per-feature attribution
  ("which inputs moved"), and conformal thresholds for calibrated alarm rates.

## License

MIT.
