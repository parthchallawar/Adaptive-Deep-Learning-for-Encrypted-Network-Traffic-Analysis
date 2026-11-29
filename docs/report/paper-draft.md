# Anytime, Open-World Classification of Encrypted Flows from Packet Metadata

**Paper draft, cut from `docs/report/report.md`.** Parth Challawar. 29 November 2026.
The venue and page limit are not chosen yet (spec 021 open question). This draft targets
about 8 pages in a two-column format. Every number is from `results/summaries/`; see the
report for full tables and Appendix A for reproducibility.

---

## Abstract

Encrypted traffic leaves operators only packet metadata. Most metadata classifiers wait for
the whole flow, assume every application is known, and are evaluated once. We study the
setting operators actually face:

* decide after each of the first 30 packets whether to name the application, reject it as
  unknown, or wait;
* hold a mean packet budget;
* keep working while traffic drifts for months.

Our system, AnytimeETC, pairs a 0.89 M-parameter causal **Prefix-Aware Transformer** with
self-supervised next-packet and prefix-to-flow pretraining. On top of it sit a calibrated
three-way stopping rule, a PI budget controller and a label-free CUSUM drift monitor. All of
it is evaluated on 22 weeks of CESNET-TLS-Year22 with 30 held-out applications.

* Prefix training gives the best early accuracy (AUC_K 0.826 vs 0.793 for a GRU, three
  seeds).
* The PAT loses about a fifth of the GRU's accuracy under 10% packet loss.
* Pretraining adds 6–7 points after 1–3 packets, but not after 5, and it adds no robustness
  of its own.
* The unknown score reaches AUROC 0.910 after 8 packets.
* The controller tracks the budget within 5% over 18 weeks.

We also report the negative results in full: our learned stopping rule does not beat a
confidence threshold or a fitted-value policy; early rejection of unknowns is short of our
pre-registered bar; and the best drift signal (class-prior shift, Spearman −0.90 with
macro-F1) does not warn ahead of the accuracy drop.

## 1. Introduction

Encryption (TLS 1.3, ECH, QUIC) leaves a flow's packet sizes, directions and timings
visible. Prior metadata classifiers [4, 5, 9] score completed flows. Early classifiers
[6, 7, 8] stop on confidence or with reinforcement learning, but do not condition unknown
detection on prefix length, do not hold a system budget, and do not use self-supervision.
We ask whether one model can be trained, calibrated and controlled as an *anytime,
open-world* decision process, and whether self-supervised pretraining helps the *earliest*
decisions in particular.

**Contributions.**

* **C1.** Prefix-predictive SSL for a causal packet Transformer.
* **C2.** A three-way stopping rule with a calibrated commit-safety head and a K-conditioned
  unknown score.
* **C3.** A PI controller for a mean-packet budget.
* **C4.** An evaluation protocol that reports every metric as a function of prefix length and
  of test week.

Five hypotheses (H1–H5) and their pass bars were fixed before any run. We report every
verdict, including the failures.

## 2. Related work

* **Pretrained traffic models.** Byte-level models (ET-BERT [1], NetMamba [2], netFound [3])
  read payload or headers and need large compute. Metadata-only pretraining (30pktTCNET [4],
  FlowCLIP [5]) uses domain-name supervision and whole flows.
* **Early classification.** ECHO [6] uses one confidence threshold over a cascade; FastFlow
  [7] stops with Q-learning; CAPE-Net [8] adds per-class thresholds, an energy gate at
  K ≥ 10 and CUSUM monitors, but no SSL, no budget and no loss-robustness study.
* **Open-set classification.** Open-set traffic classifiers [9] score complete flows.
* **Early time-series classification.** Methods such as ELECTS [11] have not been applied
  to packet-prefix Transformers.

We compare against *our re-implementations of the ECHO, CAPE-Net and FastFlow decision
rules on our backbone* (P-ECHO, P-CAPE, P-RL).

## 3. Method

**Backbone.**

* **Input.** Each packet's embedding sums its size, inter-packet-time, direction and push
  tokens and a position embedding, plus a linear side channel carrying the exact size.
* **Encoder.** Causal attention (d = 128, 4 layers, 4 heads, FFN 512) gives a representation
  `z_k` after every prefix k in one pass.
* **Heads.** Class logits, commit safety, next-packet size / time / direction / end, and a
  128-d projection.

**Pretraining.** `L = L_NPP + L_PFC`.

* NPP is cross-entropy on the next packet's tokens and an end-of-flow target.
* PFC is a symmetric InfoNCE loss (τ = 0.1) between a random prefix (K ~ U{3..30}) of a
  drop/reorder/jitter-augmented view and the full flow of a jittered view. Flows with
  identical token sequences are masked out of each other's negatives.

**Fine-tuning.** `L = L_cls + 0.2 L_sd + L_safe + 0.1 L_NPP` over all prefixes:

* a prefix cross-entropy ramp `w_k = min(1, k/8)`;
* self-distillation from the flow's last position;
* a safety head trained on detached logits.

Class-balanced sampling, EMA weights, and early stopping on validation AUC_K. The *tuned*
recipe uses dropout 0 and label smoothing 0; each had cost about one point of AUC_K in
ablation.

**Calibration (validation only).** Logit adjustment for the sampling prior, per-K
temperature, and per-K isotonic maps so that `p_safe(K) ≈ P(correct | commit at K)`.

**Unknown score.** `u_k` is a weighted sum of standardised energy, relative Mahalanobis
distance in the projection space, and mean next-packet NLL. Thresholds are per-K quantiles
on *known* validation flows, so one target `f` gives the same false-alarm rate at every K.

**Safe-Stop.** Reject if `k ≥ k_ood` and `u_k ≥ θ_reject(k)`. Otherwise commit if
`k ≥ k_min` and `p_safe_k ≥ θ_commit`. A forced decision is made at the flow's last packet.

**Controller.** Between windows of 2,000 flows:

```
e = (B_obs − B*)/B*
I ← clip(I + e)
θ_commit ← σ(logit θ_commit − kp·e − ki·I)
```

with clipping, freezing and gain-halving rails. The gains are chosen on validation
(kp = 3).

**Drift monitor.** CUSUM on six label-free window statistics (5,000 flows): mean K, commit
rate, reject rate, mean `p_safe` at commit, next-packet NLL, and class-prior KL. Each is
standardised and thresholded on validation windows only.

## 4. Experimental setup

* **Data.** CESNET-TLS-Year22 [10], weeks 11–52, at a 3% uniform sample (12,521,630 flows,
  180 services).
* **Split.** Train weeks 11–26, validation 27–30, test 31–34 (250,000 flows, 25,308 of them
  unknown), drift 35–52.
* **Open set.** 30 services are held out of training as unknowns, the same 30 in validation
  and test. Nothing is fitted on unknown flows.
* **Leakage.** No shared sessions across splits, a train-only standardiser, strict time
  order, and day-boundary trimming.
* **Baselines.** GRU (B3, causal), full-flow PAT (B5), and a per-K CNN (B2).
* **Seeds.** Three for the tuned PAT pair and B3; one elsewhere, labelled.
* **Compute.** Training ran on Kaggle T4 GPUs (24 runs, about 20 GPU-hours); timings were
  measured on a laptop CPU.

## 5. Results

### 5.1 Early accuracy (H1)

| Model | seeds | acc@1 | acc@3 | acc@5 | acc@8 | acc@30 | AUC_K |
|---|---|---|---|---|---|---|---|
| PAT tuned, SSL | 3 | **16.8** | **59.4** | **77.7** | **85.9** | 89.4 | **0.826 ± 0.004** |
| PAT tuned, scratch | 3 | 10.5 | 52.1 | 75.3 | 85.3 | 89.1 | 0.813 ± 0.001 |
| B3 GRU | 3 | 10.9 | 50.8 | 73.5 | 82.6 | 87.2 | 0.793 ± 0.002 |
| B5 PAT full flow | 1 | 2.0 | 28.1 | 60.1 | 79.3 | **91.5** | 0.786 |

![Accuracy vs K](../../results/summaries/figures/p3_acc_vs_k.svg)

* SSL beats scratch by +6.3 points at K = 1 and +7.3 at K = 3. Every seed is above the
  3-point bar; the paired bootstrap intervals are about ±0.2.
* At K = 5 the gain is only +2.4, and no seed reaches 3.
* At 10% labels the gain shrinks (one seed).

**H1 is partly supported.** The masked-only SSL comparison was not run.

### 5.2 Robustness (H5)

At 10% packet drop, AUC_K falls by:

| Model | Fall |
|---|---|
| PAT, SSL or scratch | 0.028 |
| B5 PAT, full flow | 0.049 |
| B2 CNN | 0.109 |
| B3 GRU | 0.151 |

After 8 packets with 10% dropped, the PAT is right 83.1% of the time and the GRU 66.2%. SSL
adds nothing over scratch (**H5 not supported**). Prefix fine-tuning together with its light
augmentation is the likely cause; separating the two is future work.

![Robustness](../../results/summaries/figures/p3_robustness.svg)

### 5.3 Unknown detection (H3)

* u reaches AUROC 0.766 / 0.783 at K = 2 / 3 against 0.653 / 0.748 for energy, and 0.910 at
  K = 8 (bar 0.85).
* From K = 5 on, energy alone is as good.
* At a 5% false-alarm rate, unknowns are rejected at mean K 7.2 instead of 10: 28.3% earlier,
  short of the 30% bar. At 2% the gain is 4.0%.

### 5.4 Stopping and budget (H2, H4)

* **Accuracy at mean K 6.** Safe-Stop 88.1, P-ECHO 88.8, P-RL 89.2, P-CAPE 79.1.
* **Pareto area.** P-RL 0.858, P-ECHO 0.854, Safe-Stop 0.785.
* **Open world.** Reject-first commits fewer unknown flows (44.8% vs 46.5%) at no extra
  packets.

**H2 is not supported** beyond this safety ordering.

* **Tracking.** The controller holds the budget to 2.8 / 3.6 / 4.5% error at targets 4 / 6 /
  8 over the drift weeks.
* **Contrast.** A static threshold also holds (3.1 / 3.5 / 6.2%), because drift moves
  accuracy, not packet counts.
* **Target step.** Under a step 8 → 5 → 8, the controller's error is about 6% against 26%.

**H4 is partly supported.**

![Pareto fronts](../../results/summaries/figures/p4_pareto.svg)

### 5.5 Drift and cost

* **Decay.** Over 18 weeks, accuracy under Safe-Stop falls 6.4 points (SSL PAT) and 7.7
  (GRU). Macro-F1 falls about 13 points for every model. Early prefixes do not decay faster
  than late ones.
* **Drift signals.** Class-prior KL (Spearman −0.90) and next-packet NLL (−0.89) track the
  weekly macro-F1. The KL alarm fires in the week of a 3-point drop or one week after, not
  before.
* **Cost.** 2.49 ms per flow on a laptop CPU. The streaming step takes 1.65 ms, which misses
  our 1 ms bar because of eager-framework overhead.
* **Service.** A local service reproduces the offline decisions exactly (0 of 400 flows
  differ) at about 300 packet events/s.

## 6. Limitations

* **Evidence.**
  * One dataset with mild drift; no cross-protocol test.
  * One draw of unknown classes.
  * One-seed rows for B5, B2 and the ablations.
  * Re-implemented, not reproduced, prior decision rules.
  * No false-alarm rate for the drift monitor.
* **Claims.** We classify web services and flag unseen ones; we make no claim about attack or
  fraud detection.

## 7. Conclusion

Training a packet Transformer on every prefix gives early accuracy and, unexpectedly, about
5× robustness to packet loss. Self-supervision helps the first three packets. The value of a
learned stopping rule over a well-calibrated confidence threshold is *not* established, and
the honest answer to "does the controller matter under drift?" on this year of data is "only
when the target changes".

## References

As in `docs/report/report.md`, references 1–14.
