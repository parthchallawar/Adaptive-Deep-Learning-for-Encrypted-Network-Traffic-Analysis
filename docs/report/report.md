# AnytimeETC: Early, Open-World Classification of Encrypted Network Traffic under a Packet Budget

**Final-year project report.** Parth Challawar. Draft of 29 November 2026 (plan phase 7, spec 021).

> **How this report was made.** Every number in it comes from a generated table in
> `results/summaries/` (`phase3_table.md`, `phase4_table.md`, `phase5_table.md`,
> `main_table.md`, `reproducibility.md`) or from the per-run result files those tables are built
> from. Every figure is drawn by `scripts/make_report_figures.py`. The single command
> `python scripts/make_report.py` rebuilds all of them, and `--pdf` also prints this file.
> No pass mark was moved after its result was seen. Where a metric was *added* after a
> result was seen, the text says so.

## Abstract

Almost all internet traffic is now encrypted, so a network operator can see only the
*metadata* of a connection: the size, direction and timing of its packets. This project
builds and evaluates **AnytimeETC**. It reads that metadata one packet at a time and,
after each of the first 30 packets, chooses to **name the application**, **reject the flow as
unknown**, or **wait for another packet**. A feedback controller holds the average number of
packets read to an operator's target, and a label-free monitor watches for the model getting
worse as traffic changes over the weeks.

The backbone is a small causal **Prefix-Aware Transformer (PAT)** with 885,821 parameters. It
is pretrained without labels by predicting the next packet and matching a flow's prefix to
the whole flow, then fine-tuned on every prefix length. On CESNET-TLS-Year22 (12.5 M flows
from 2022, 150 known and 30 held-out applications, train weeks 11–26, test weeks 31–34):

* The tuned SSL PAT is the best early classifier tested. Its early-accuracy score is
  AUC_K 0.826 ± 0.004, against 0.793 ± 0.002 for a GRU baseline (three seeds). It is ahead
  at every prefix length.
* Under 10% packet loss it loses about a fifth of what the GRU loses (−0.028 against −0.151).
* Pretraining adds 6.3 and 7.3 points of accuracy after 1 and 3 packets in every seed. It
  misses the 3-point bar at 5 packets (+2.4) and gives no robustness gain of its own, so
  hypothesis H1 is only **partly supported** and H5 is **not supported**.
* The unknown score reaches AUROC 0.910 after 8 packets. It does not reject unknown flows
  30% earlier than a fixed checkpoint (28.3% at best).
* The learned stopping rule beats an energy gate but **not** a confidence threshold or a
  fitted-value policy.
* The budget controller holds the mean packets read within 2.8–4.5% of target over 18 drift
  weeks. A static threshold does almost as well, because this year's drift is mild.
* A class-prior shift signal follows the weekly macro-F1 closely (Spearman −0.90), but it
  alarms in the same week as the accuracy drop, not before it.
* The model runs in 2.49 ms per flow on a laptop CPU. A local service streams decisions that
  equal the offline replay on all 400 test flows.

---

## Contents

1. Introduction
2. Related work
3. Problem setting and definitions
4. Data and evaluation protocol
5. Method I: the PAT, self-supervised pretraining, prefix training, calibration
6. Method II: unknown score, Safe-Stop, budget controller, drift monitor
7. Results: early accuracy (H1)
8. Results: robustness (H5)
9. Results: stopping, unknown detection and budget (H2, H3, H4)
10. Results: drift and efficiency
11. System and demonstration
12. Limitations
13. Conclusion and future work

Appendices: A, reproducibility · B, experiments planned but not run · C, glossary ·
References.

---

## 1. Introduction

### 1.1 The problem

TLS 1.3, Encrypted Client Hello and QUIC hide the payload of a connection, and more and more
of the handshake too. Operators still have to know roughly what a connection is: to give
video and calls the right quality of service, to plan capacity, and to notice traffic that
does not belong on their network. What stays visible is metadata. For each packet that is its
size, its direction (client to server or back), the time since the previous packet, and a
few TCP flags.

Research on classifying traffic from this metadata usually works on **complete flows**. It
asks one question at a time: how accurate the model is, how it handles unknown apps, or how
it copes with drift. A real network asks all of these together:

* **Early.** A decision after 3–8 packets lets the network act while the flow is still
  running, and costs less work per flow.
* **Open world.** New applications appear all the time. The classifier must be able to say
  "I do not know this one" instead of forcing a wrong name.
* **Budget.** The operator wants to fix how much work is done on average, for example "read
  at most 6 packets per flow on average", and have the system keep to that.
* **Drift.** Applications change over weeks and months, so the model slowly gets worse. The
  operator needs a warning that does not depend on labels, which are not available live.

### 1.2 A motivating case (motivation only)

In late 2026, news reports described Indian non-bank lenders losing over Rs 65 crore because
attackers sent loan-release commands from cloud servers whose addresses the lenders' firewalls
trusted. The firewall asked "is this address trusted?". A behavioural check would ask "does
this encrypted connection *behave* like our genuine client?". This project does **not** detect
fraud and makes no such claim. The case shows why early, open-world behavioural checks on
encrypted metadata matter, and `docs/future-work.md` (FEP-1) lists what a real fraud study
would need that this project does not have.

### 1.3 The thesis

> *An encrypted-traffic classifier should be trained, calibrated and controlled as an anytime,
> open-world decision process over packet prefixes, and self-supervised prefix-predictive
> pretraining is what makes such a process data-efficient and drift-robust.*

### 1.4 Contributions

| ID | Contribution | Where tested | Outcome in one line |
|---|---|---|---|
| C1 | Prefix-predictive self-supervised pretraining (next-packet prediction + prefix-to-flow contrastive alignment) for a causal packet Transformer | H1, H5 (sections 7, 8) | Helps the first 1–3 packets clearly; no robustness gain of its own |
| C2 | A three-way stopping rule (continue / commit / reject) with a learned commit-safety head and a prefix-conditioned unknown score | H2, H3 (section 9) | Safer order in the open world; not the most accurate stopper |
| C3 | A feedback controller that holds a packet budget under drift | H4 (section 9) | Holds the budget; static threshold nearly as good on this data |
| C4 | One evaluation protocol that reports accuracy, earliness, unknowns, drift and cost as functions of prefix length K and of test week | sections 7–10 | Built and used for every result; narrower than first planned (one dataset) |

A finding that was **not** a stated contribution turned out to be the strongest result:
every prefix-trained PAT is about five times more robust to lost packets than the GRU
baseline (section 8).

### 1.5 Hypotheses (spec 000, fixed before any run)

| ID | Hypothesis | Verdict |
|---|---|---|
| H1 | Prefix-predictive SSL improves accuracy at K ≤ 8 and cuts packets-to-decision at equal accuracy | **partly supported** |
| H2 | The learned commit-safety head dominates confidence thresholds and an RL-style policy on the accuracy-vs-packets front | **not supported** (one safety claim survives) |
| H3 | A prefix-conditioned unknown score rejects unknown apps earlier and with higher AUROC than a fixed-checkpoint energy score | **partly supported** (AUROC bars met, earliness bar missed) |
| H4 | The controller holds mean packets within 5% of target over 18 drift weeks while a static threshold drifts | **partly supported** (tracking met, contrast not shown) |
| H5 | Drop/jitter-augmented SSL improves robustness to 5–20% packet loss and reordering | **not supported** |

---

## 2. Related work

This section summarises `docs/research-analysis.md` §2, which surveyed the literature up to
September 2026. *Before submission, search again for papers published since then (plan
phase 7, risk table).*

**Pretrained traffic models.** ET-BERT [1], YaTC, NetMamba [2] and TrafficFormer pretrain on
packet bytes. They read payload or header bytes, so they are not metadata-only, and their
cost is far beyond a free Kaggle GPU. netFound [3] uses header fields at 53–663 M parameters.
The closest metadata-only work is CESNET's universal embedding / 30pktTCNET [4] and
FlowCLIP [5]. Both use the same first-30-packets input as this project, but they are trained
with domain-name supervision and evaluated on whole flows. **None of this work studies
partial flows.**

**Early and adaptive flow classification.** ECHO [6] cascades per-time-window classifiers
behind one confidence threshold. FastFlow [7] learns a per-flow stop with Q-learning and
synthetic unknowns. TINIEE and P4 early-exit work stop inside the network by depth. The
closest work is **CAPE-Net** (preprint, August 2026) [8]: a GRU/LSTM with 18 exits along the
packet axis, per-class Learn-Then-Test thresholds, an energy unknown gate at K ≥ 10, and
CUSUM drift monitors with bias repair. It has no self-supervision, no system budget and no
packet-loss robustness study. Its own limitations section names label-free repair as future
work.

**Open-set traffic classification.** Reject-option CNNs on CESNET-TLS22 [9], RoNeTC,
SepSpace, evidential deep learning and Mahalanobis p-values all score a **completed** flow.
None calibrates "unknown" as a function of how many packets have been seen.

**Drift.** The CESNET-TLS-Year22 authors report accuracy falling from 96.3% one week after
training to 90.5% eight weeks after [10]. Self-evolving classifiers and UniAlign adapt to
drift, but none studies how drift interacts with early stopping and budgets.

**Early classification of time series.** ELECTS [11], Stop&Hop [12] and DQeND give a
toolbox of learned halting rules. They have not been applied to Transformer models of
packet prefixes.

**Gap.** No published system trains, calibrates and controls a metadata-only classifier as
one anytime, open-world process, and no one has tested whether self-supervised pretraining
helps *early* decisions. This project tests both, and compares against **our
re-implementations of the CAPE-Net and FastFlow decision rules on our own backbone**
(P-CAPE, P-RL), not against their published systems.

---

## 3. Problem setting and definitions

* **Flow.** A bidirectional 5-tuple connection. Its direction is relative to the side that
  opened it.
* **PPI (per-packet information).** For the first `K_max = 30` *payload-carrying* packets,
  the tuple `(ipt_ms, direction, size, push_flag)`. ACK-, SYN- and FIN-only packets count
  towards flow statistics but not towards PPI slots. The layout matches CESNET DataZoo, so
  flows built from PCAPs and flows from the published CSVs are interchangeable.
* **Prefix K.** The first K packets of a flow's PPI, 1 ≤ K ≤ 30. For a flow shorter than K,
  the effective prefix is `min(K, ppi_len)`.
* **Decision.** At each K the system emits `COMMIT(class)`, `REJECT(unknown)` or `CONTINUE`.
  A flow's outcome is its first non-`CONTINUE` decision. If nothing fires before
  `K = min(30, ppi_len)`, a forced decision is made there.
* **Budget.** A target on E[K], the mean number of packets read per flow.
* **Main metrics.**
  * **acc@K:** accuracy on known-class flows after K packets.
  * **AUC_K:** the mean of acc@1 … acc@30, one number for early accuracy.
  * **k95:** the first K at which accuracy reaches 95% of full-flow accuracy.
  * **macro-F1:** classes weighted equally, so rare apps count.
  * **Unknown AUROC:** how well a score separates the 30 held-out applications from the 150
    known ones (0.5 = guessing, 1 = perfect).
  * **ECE:** the gap between the model's confidence and its real accuracy.
  * **Pareto area:** the area under a policy's accuracy-vs-mean-K front.
  * **Budget tracking error:** mean absolute error of the realised mean K relative to the
    target.

---

## 4. Data and evaluation protocol

### 4.1 Datasets

| ID | Dataset | Role | Status |
|---|---|---|---|
| D1 | CESNET-TLS-Year22: TLS traffic from a 100 Gbps ISP backbone, all of 2022, 180 web services labelled from SNI [10] | All headline results | Weeks 11–52 exported at a 3% uniform seeded sample: **12,521,630 flows**, each day checked against the dataset's own statistics file |
| D2 | CESNET-QUIC22 | Cross-protocol transfer | Not exported (limitation, section 12) |
| D3 | ISCX VPN-nonVPN 2016 | PCAP pipeline check | 2 of 5 archives, 130,303 flows. 81% of flows are one class, so only balanced metrics mean anything |
| D4 | USTC-TFC2016 | Pipeline and anomaly check | 403,394 flows. 90% are exact duplicates (accuracy ceiling 0.9126), so never used for headline results |

Weeks 1–10 of D1 are left out because the dataset's authors document an exporter artefact in
week 10. After a Kaggle pull, five local weeks (48–52) turned out to be silently incomplete.
They were re-pulled, and `scripts/check_shards.py` now checks every array against its
metadata.

### 4.2 Split (`configs/splits/d1_open.yaml`)

| Split | Weeks of 2022 | Use |
|---|---|---|
| train | 11–26 | Training on the 150 known applications only; the feature standardiser is fitted here |
| val | 27–30 | Early stopping, calibration, every threshold and every controller gain |
| test_id | 31–34 | The unbiased test: 250,000 flows (the evaluation cap), of which 25,308 are unknown |
| test_drift | 35–52 | 18 drift weeks: 20,000 flows per week in phase 4, cut to 18,000 per week in phase 5 |

**Open set.** 30 of the 180 applications are held out of training and appear only as
"unknown". The same 30 are unknown in `val` and in `test_id`. Nothing is ever fitted on
unknown validation flows (a test in `tests/inference/test_unknown.py` enforces this), so
the test-time unknowns stay unseen.

**Leakage rules** are enforced when a split is loaded (`evaluation/protocol.py`,
`LeakageError`):

* no session appears in two splits;
* one standardiser, fitted on training weeks only;
* no unknown-class flow in training;
* strict time order between splits;
* trimming at day boundaries, added after a real artefact reached across a split boundary.

**Statistics.** Headline groups are trained with three seeds and reported as mean ± std.
Paired differences between two models on the same flows use a 1,000-resample bootstrap
(`evaluation/bootstrap.py`). One-seed results are labelled "one seed" everywhere.

---

## 5. Method I: the model and its training

### 5.1 Prefix-Aware Transformer (PAT)

* **Input.** Each packet is the sum of four embeddings (size bin, inter-packet-time bin,
  direction, push flag), a position embedding, and a linear side channel of 4 standardised
  continuous values that carries the exact packet size (1,460 exact sizes fall into only
  53 size bins). A `[BOS]` token comes first. Index 0 always
  means "no packet".
* **Backbone.** A causal Transformer encoder with `d_model = 128`, 4 layers, 4 heads, FFN 512
  and pre-LayerNorm. Because attention is causal, the output at position k depends only on
  packets 1..k. One forward pass therefore gives a prediction after *every* prefix length.
* **Heads at every position.**
  * class logits;
  * a commit-safety logit (is the current prediction correct?);
  * next-packet heads for size, inter-packet time, direction and end-of-flow;
  * a 128-d projection for unknown scoring.
* **Size and cost.** 885,821 parameters and 55.3 MFLOP for a full flow (spec 013's budget
  was under 2 M parameters).

### 5.2 Self-supervised pretraining (NPP + PFC)

Two objectives on unlabelled training flows:

* **NPP (next-packet prediction).** Cross-entropy on the next packet's size bin, time bin
  and direction, plus a binary end-of-flow target. Because the model is causal, every
  prefix learns what the rest of its flow looks like.
* **PFC (prefix-to-flow contrastive alignment).** A CPC-style InfoNCE loss (temperature 0.1)
  between a random prefix (K drawn uniformly from 3..30) of one augmented view and the full
  flow of another view. The prefix view gets packet drop (p up to 0.2), reordering and timing
  and size jitter. **Twin masking** removes flows with identical token sequences from each
  other's negatives: 3.9% of anchors in a 4,096-flow batch had such a twin on D1's training
  weeks.

The loss is `L = L_NPP + 1.0 · L_PFC`. The run used AdamW with a OneCycle schedule, batch
4,096, mixed precision and 8 epochs on a Kaggle T4. There was no collapse (Figure 6, left).

### 5.3 Prefix fine-tuning

All positions are supervised in one pass:

```
L = L_cls + 0.2·L_sd + 1.0·L_safe + 0.1·L_NPP
```

* `L_cls`: prefix cross-entropy weighted by a ramp `w_k = min(1, k/8)`.
* `L_sd`: self-distillation from the flow's own last position, with a detached teacher.
* `L_safe`: binary cross-entropy of the safety head against "is argmax correct", computed on
  detached logits.
* `L_NPP`: keeps the next-packet heads alive for the unknown score and the drift monitor.

Training samples classes in a balanced way, keeps an EMA of the weights, and stops early on
**validation AUC_K**, not on full-flow accuracy. SSL-initialised runs use a layer-wise
learning-rate decay of 0.85.

**The tuned recipe.** The default recipe from spec 008 used dropout 0.1 and label smoothing
0.1. Each costs about one point of AUC_K (Figure 5). The recommended recipe
(`configs/train/ft_pat_{,ssl_}d1_tuned.yaml`) sets both to 0 and trains for 8 epochs. The
default recipe is kept unchanged as the ablation reference.

### 5.4 Calibration

All three steps are fitted on validation only:

1. **Logit adjustment** removes the class prior that balanced sampling taught the model:
   `cls + log π_nat − log π_samp`.
2. **Per-K temperature scaling** (30 scalars) is applied to the adjusted logits.
3. **Per-K isotonic regression** maps the safety head to an observed correctness rate, so
   `p_safe(K) ≈ P(correct | commit at K)`.

### 5.5 Baselines

* **B2 CNN.** A 1-D convolutional network on whole flows with masked batch normalisation.
  It is evaluated on its own grid of 13 prefix lengths.
* **B3 GRU.** A causal recurrent network that reads one packet at a time: the fair early
  baseline.
* **B5 PAT (full flow).** The same Transformer, trained only on whole flows, with no prefix
  training and no augmentation.

A planned XGBoost baseline on prefix statistics (B1) was removed by owner decision after its
D1 run did not finish.

---

## 6. Method II: deciding, budgeting and monitoring

All four pieces live in `src/adl_etc/inference/`. That code is **torch-free**, so the offline
experiments and the live service run the same code.

### 6.1 Unknown score (`inference/unknown.py`)

At each K the score combines three signals:

* **energy** of the adjusted logits;
* a **relative Mahalanobis** distance of the normalised projection to the nearest
  class-conditional Gaussian, minus its distance to a class-free background Gaussian;
* a **surprise** term: the mean next-packet negative log-likelihood over packets 2..k.

Each signal is standardised on known validation flows, and the score is
`u_k = w_E z(E_k) + w_M z(M_k) + w_S z(S_k)`. The reject threshold at K is a quantile of
`u_k` over known validation flows, so one false-positive target `f` means the same false
alarm rate at every K.

### 6.2 Safe-Stop (`inference/policy.py`)

For flow length `L = min(k_cap, ppi_len)`, at each prefix k:

```
reject_now = k >= k_ood and u_k >= theta_reject(k)
commit_now = k >= k_min and p_safe_k >= theta_commit
reject-first (default): REJECT if reject_now, elif COMMIT if commit_now
at k == L with nothing fired: forced REJECT if u_k >= theta_reject(k), else forced COMMIT
```

**Baselines, all replayed from the same score files:**

* **P-ECHO:** a confidence threshold, after ECHO.
* **P-CAPE:** an energy gate at a fixed K with confidence exits, after CAPE-Net's rule.
* **P-RL:** an offline fitted-value stopping policy, standing in for FastFlow's learned stop.

### 6.3 Budget controller (`inference/controller.py`)

A proportional-integral loop runs **between windows** of 2,000 decided flows. It moves the
commit threshold so that the realised mean K tracks the target B\*:

```
e   = (B_obs − B*) / B*
I   = clip(I + e, −i_max, i_max)
phi = logit(theta) − (kp·e + ki·I)
theta = clip(sigmoid(phi), theta_min, theta_max)
```

Safety rails:

* `theta` stays within `[theta_min, theta_max]`;
* the update is frozen when a window has too few flows;
* an unreachable target logs a "budget infeasible" event;
* the gains are halved when the error keeps changing sign.

The gains were chosen on validation scores with `kp` searched up to 6. Every PAT run picked
`kp = 3`.

### 6.4 Drift monitor (`inference/drift.py`)

The monitor computes six label-free signals over windows of 5,000 decided flows:

* mean K;
* commit rate;
* reject rate;
* mean `p_safe` at commit;
* mean next-packet NLL;
* **class-prior KL**, the KL divergence of the committed-class histogram from validation's.

Each signal has a CUSUM detector standardised on validation windows. Its threshold `h` is
the smallest value that raises no alarm on validation. A combined level turns the alarms into
"warn" and "alarm". When the controller is running, mean K and commit rate are held by design,
so the monitor watches the controller's threshold instead.

---

## 7. Results: early accuracy (H1)

![Accuracy after each packet](../../results/summaries/figures/p3_acc_vs_k.svg)

*Figure 1. Accuracy on known applications after each packet, test weeks 31–34. Bands show
the min–max over three seeds. B2 is evaluated only on its own K grid (dots).*

**Table 1. Test (`test_id`), clean. Mean ± std over seeds; one value = one seed.**

| Model | Seeds | acc@1 % | acc@3 % | acc@5 % | acc@8 % | acc@30 % | AUC_K | macro-F1 | k95 | ECE@30 |
|---|---|---|---|---|---|---|---|---|---|---|
| **PAT tuned, SSL init** | 3 | **16.8 ± 1.2** | **59.4 ± 0.5** | **77.7 ± 0.5** | **85.9 ± 0.6** | 89.4 ± 0.4 | **0.826 ± 0.004** | 0.830 ± 0.005 | 8 | 0.034 ± 0.004 |
| PAT tuned, scratch | 3 | 10.5 ± 1.0 | 52.1 ± 1.2 | 75.3 ± 0.6 | 85.3 ± 0.2 | 89.1 ± 0.1 | 0.813 ± 0.001 | 0.822 ± 0.002 | 8 | 0.029 ± 0.002 |
| PAT default, SSL init | 1 | 9.8 | 44.6 | 70.1 | 82.9 | 87.7 | 0.791 | 0.796 | 9 | 0.050 |
| B3 GRU | 3 | 10.9 ± 0.3 | 50.8 ± 1.0 | 73.5 ± 0.1 | 82.6 ± 0.2 | 87.2 ± 0.3 | 0.793 ± 0.002 | 0.782 ± 0.003 | 9 | 0.050 ± 0.002 |
| B5 PAT (full flow) | 1 | 2.0 | 28.1 | 60.1 | 79.3 | **91.5** | 0.786 | **0.861** | 11 | 0.046 |
| B2 CNN (per-K) | 1 | 0.9 | 23.0 | 54.3 | 77.1 | 90.5 | 0.613\* | 0.837 | 12 | 0.106 |

\* B2's AUC_K averages its own 13-value grid and is not comparable with the others.
Source: `phase3_table.md` §1.

**What it shows.**

* **Against the GRU.** The tuned SSL PAT is ahead of B3 at every K, by 5.9, 8.6, 4.2, 3.3 and
  2.2 points at K = 1, 3, 5, 8 and 30. It also has the better macro-F1 (0.830 vs 0.782) and
  better calibration (ECE 0.034 vs 0.050).
* **Against the full-flow models.** B5 and B2 are better on whole flows (91.5 and 90.5 vs
  89.4 at K = 30) and much worse early (60.1 and 54.3 vs 77.7 at K = 5). Training on prefixes
  trades 1–2 points at the end for 17–23 points after 5 packets.
* **The recipe matters.** The default recipe does *not* beat B3 (AUC_K 0.791 vs 0.793). The
  tuned recipe is what makes the PAT win.

![The first eight packets](../../results/summaries/figures/p3_acc_zoom.svg)

*Figure 2. The first eight packets (mean ± std over three seeds). The scratch PAT trails B3
only at K = 1, so the earliest lead comes from pretraining.*

### 7.1 Does pretraining help early decisions?

![SSL gain per seed](../../results/summaries/figures/p3_ssl_gain.svg)

*Figure 3. SSL minus scratch, paired bootstrap on the same test flows, per seed (1,000
resamples; each 95% interval is about ±0.1–0.2 points). Source: `phase3_table.md` §4.*

| Criterion (spec 007, fixed in advance) | Scratch | SSL | Difference (per seed) | Verdict |
|---|---|---|---|---|
| ≥ 3 points at K = 1 | 10.5 | 16.8 | +6.3 (+6.1, +8.5, +4.2) | **met** |
| ≥ 3 points at K = 3 | 52.1 | 59.4 | +7.3 (+6.2, +8.7, +7.0) | **met** |
| ≥ 3 points at K = 5 | 75.3 | 77.7 | +2.4 (+2.8, +2.9, +1.5) | **not met** |
| ≥ 5 points with 10% labels, K ≤ 5 | – | – | +3.4 / +2.0 / +0.6 (one seed, default recipe, validation) | **not met** |
| ≥ 10% fewer packets to equal accuracy (phase 4) | – | – | 12.4% fewer at an 80% target, 8.6% at 85% | **met at 80%, not at 85%** |
| Comparison with masked-only SSL | – | – | not run (Appendix B) | **untested** |

Overall AUC_K rises from 0.813 to 0.826. The per-seed paired gains are +0.016, +0.013 and
+0.008, each with an interval above zero.

![Fewer labels](../../results/summaries/figures/p3_labels.svg)

*Figure 4. With fewer labels the SSL gain shrinks instead of growing (default recipe,
validation, one seed; gaps under half a point are within seed noise).*

**H1 verdict: partly supported.** Pretraining reliably helps the earliest decisions
(K ≤ 3) by 6–7 points in every seed. It misses the bar at K = 5 and at 10% labels. The
low-label criterion was judged on one seed of the *default* recipe, and the masked-only
comparison was never run (Appendix B).

### 7.2 Design ablations and training curves

![Ablations](../../results/summaries/figures/p3_ablation.svg)

*Figure 5. One change at a time against the 4-epoch reference (validation AUC_K, one seed).
Removing dropout (+0.013) or label smoothing (+0.011) helped most, which led to the tuned
recipe. The other changes moved AUC_K by under 0.005, within what one seed can resolve.*

![Training curves](../../results/summaries/figures/p3_training.svg)

*Figure 6. Left: the pretraining task improves every epoch with no collapse. Right:
validation AUC_K during fine-tuning (seed 0); the SSL start stays ahead throughout.*

![Calibration](../../results/summaries/figures/p3_reliability.svg)

*Figure 7. Reliability of the SSL PAT at K = 30 (seed 0, test). Points close to the diagonal
mean the confidence can be trusted, which the stopping rules depend on.*

---

## 8. Results: robustness (H5)

All models see the *same* damaged flows: each condition's random draw depends only on its
name and seed, so the comparisons are paired.

![Robustness](../../results/summaries/figures/p3_robustness.svg)

*Figure 8. Change in AUC_K when 5%, 10% or 20% of packets are dropped at test time.*

**Table 2. Change in AUC_K under damage (`phase3_table.md` §2).**

| Model | Seeds | drop 5% | drop 10% | drop 20% | reorder 5% | IPT jitter 0.2 | acc@8 % at drop 10% |
|---|---|---|---|---|---|---|---|
| PAT tuned, SSL init | 3 | −0.012 | **−0.028** | −0.073 | −0.025 | −0.005 | **83.1 ± 0.5** |
| PAT tuned, scratch | 3 | −0.012 | **−0.028** | −0.072 | −0.021 | −0.006 | 82.5 ± 0.2 |
| PAT default, SSL init | 1 | −0.011 | −0.026 | −0.067 | −0.013 | −0.006 | 80.2 |
| B5 PAT (full flow) | 1 | −0.022 | −0.049 | −0.115 | −0.016 | −0.009 | 74.5 |
| B2 CNN (per-K) | 1 | −0.054 | −0.109 | −0.215 | −0.086 | −0.006 | 62.5 |
| B3 GRU | 3 | −0.077 | −0.151 | −0.286 | −0.100 | −0.026 | 66.2 ± 0.3 |

**H5 verdict: not supported.** The SSL and scratch PATs lose exactly the same under every
kind of damage, in every seed. Pretraining with drop and jitter augmentation does not add
robustness on top of prefix fine-tuning.

**The strongest finding of the project is here anyway.** Every prefix-trained PAT loses
about a fifth of what the GRU loses (−0.028 vs −0.151 at 10% drop). After 8 packets with 10%
of packets missing, the SSL PAT is still right 83.1% of the time; the GRU is right 66.2% of
the time. B5 has the same architecture with neither prefix training nor augmentation, and
it sits in between (−0.049). So the cause is prefix fine-tuning, its light drop/jitter
augmentation, or both. **Which of the two is untested**: the `abl_noaug` retrain that would
separate them was in Part A and was not run (Appendix B).

---

## 9. Results: stopping, unknown detection and budget (H2, H3, H4)

Nine runs were used: the tuned SSL PAT, the tuned scratch PAT and B3, three seeds each. One
Kaggle session (kernel v18) scored 250,000 validation, 250,000 test and 360,000 drift flows
per run. Every policy, threshold and controller was then replayed offline from those score
files. Everything fitted used validation scores only. B3 has no projection head, so it
appears only in the closed-world part of H2. Source: `phase4_table.md`.

### 9.1 H3: the unknown score

![AUROC by K](../../results/summaries/figures/p4_auroc.svg)

*Figure 9. AUROC for telling the 30 unseen applications from the 150 known ones, by K
(SSL PAT, mean of three seeds).*

| K | 1 | 2 | 3 | 5 | 8 | 12 | 20 | 30 |
|---|---|---|---|---|---|---|---|---|
| plain energy | 0.460 | 0.653 | 0.748 | 0.875 | 0.919 | 0.905 | 0.916 | 0.915 |
| **u (combined)** | 0.461 | **0.766** | **0.783** | 0.865 | 0.910 | 0.899 | 0.921 | 0.903 |
| Mahalanobis term | 0.453 | 0.716 | 0.732 | 0.789 | 0.847 | 0.829 | 0.879 | 0.796 |
| surprise term | 0.500 | 0.709 | 0.664 | 0.716 | 0.793 | 0.769 | 0.689 | 0.651 |

| Criterion | Measured | Verdict |
|---|---|---|
| AUROC of u at K = 8 ≥ 0.85 | 0.910 | **met** |
| AUROC of u at K = 30 ≥ 0.90 | 0.903 | **met** |
| u beats plain energy by ≥ 1 point at some K ≤ 8 | +0.113, all of it at K = 2 and 3 | **met** |
| Rejects unknowns ≥ 30% earlier than a fixed K = 10 energy gate, at matched false alarms | 4.0% (f = 0.02), 28.3% (f = 0.05) | **not met** |

At a 5% false-alarm target, an unknown flow is rejected at mean K 7.2 instead of 10, about
three packets earlier. That is close to the bar but short of it, and at 2% the gain is under
half a packet. The scratch model does worse (18.5% and 2.8%), so pretraining helps here too.
From K = 5 on, plain energy is as good as u or better. In practice: use u early and energy
later. **H3 is partly supported; the "30% earlier" claim must not be made.**

### 9.2 H2: the stopping rule

![Pareto fronts](../../results/summaries/figures/p4_pareto.svg)

*Figure 10. Accuracy against mean packets read, for each stopping rule (seed 0, test, closed
world). Higher and further left is better.*

![Accuracy at budget](../../results/summaries/figures/p4_budget.svg)

*Figure 11. Accuracy when each rule is set to read 4, 6 or 8 packets on average (SSL PAT,
three seeds).*

| Policy (SSL PAT, 3 seeds) | mean K 4 | mean K 6 | mean K 8 | Pareto area | smallest mean K |
|---|---|---|---|---|---|
| Safe-Stop (ours) | 81.0 ± 0.2 | 88.1 ± 0.4 | 89.7 ± 0.4 | 0.785 ± 0.005 | 2.98 |
| P-ECHO | 83.2 ± 0.4 | 88.8 ± 0.4 | 89.9 ± 0.4 | 0.854 ± 0.004 | 1.00 |
| **P-RL** | **83.3 ± 0.3** | **89.2 ± 0.5** | **90.0 ± 0.4** | **0.858 ± 0.004** | 1.00 |
| P-CAPE | 71.5 ± 0.0 | 79.1 ± 0.3 | 86.8 ± 0.4 | 0.786 ± 0.003 | 1.54 |
| B3 GRU + P-ECHO | 69.7 ± 0.6 | 83.3 ± 0.2 | 86.6 ± 0.2 | 0.779 ± 0.001 | 1.43 |

**Open world: check for "unknown" first, or commit first?**

| Order (SSL PAT) | Known accuracy % | Unknown flows committed % | Open-set macro-F1 % | Mean K (known) |
|---|---|---|---|---|
| reject-first | 83.7 ± 0.3 | **44.8 ± 0.2** | 76.1 ± 0.4 | 5.44 |
| commit-first | 83.9 ± 0.3 | 46.5 ± 0.5 | 76.2 ± 0.4 | 5.44 |

**H2 verdict: not supported, with one safety claim.**

* Safe-Stop beats P-CAPE by 9.0 points at mean K 6.
* It trails P-ECHO by 0.7 points and P-RL by 1.1 points.
* It has the smallest Pareto area of the three learned or threshold rules, partly because,
  as run, it never stops before about packet 3.

What survives is a **safety** result: checking for "unknown" before committing sends fewer
unknown flows to a wrong application (44.8% vs 46.5%), for 0.2 points of known accuracy and
no extra packets. Almost half of the unknown flows are still committed to some application.
That is a real limitation of the system.

### 9.3 H4: the budget controller

![Controller tracking](../../results/summaries/figures/p4_controller.svg)

*Figure 12. Mean absolute tracking error of the realised mean K over the 18 drift weeks
(SSL PAT, three seeds).*

| Criterion | Measured | Verdict |
|---|---|---|
| Tracking error on the drift weeks ≤ 5% | 2.8 / 3.6 / 4.5% at budgets 4 / 6 / 8 | **met** |
| A static threshold drifts ≥ 15% (the contrast) | static: 3.1 / 3.5 / 6.2% | **not met** |
| No oscillation | 2 events in the whole grid | **not met** |
| Settles in ≤ 5 windows after a target step | strict: up to 19 windows · noise-robust: at most 2 | strict **not met**, noise-robust **met** |

**Where the controller earns its place** is under a target step (8 → 5 → 8): its mean error
is about 6%, against 26% for the static threshold. On the drift weeks themselves, the drift
is too mild for the contrast to show.

The noise-robust settling metric was **added after** the strict metric was seen to measure
window noise: one window's mean K varies by about 5% for 2,000 flows. Both metrics are
reported.

**H4 verdict: partly supported.**

---

## 10. Results: drift and efficiency

Phase 5 trains nothing. It replays phase 4's score files week by week, runs the drift monitor
over the decision stream, and times the models on the laptop CPU. Source: `phase5_table.md`.

### 10.1 Weekly decay

![Weekly decay](../../results/summaries/figures/p5_decay.svg)

*Figure 13. Weekly accuracy and macro-F1 under Safe-Stop at a threshold fixed on validation
(mean K about 6). Each week is cut to 18,000 flows. Mean of three seeds.*

| Model (3 seeds) | Accuracy: test weeks → last 4 drift weeks | Change | Macro-F1 change | Mean K change |
|---|---|---|---|---|
| PAT tuned, SSL init | 0.886 → 0.823 | −6.4 pts | −12.8 pts | +0.19 |
| PAT tuned, scratch | 0.881 → 0.815 | −6.6 pts | −12.3 pts | +0.06 |
| B3 GRU | 0.841 → 0.763 | −7.7 pts | −12.7 pts | +0.34 |

All three models decay steadily and almost linearly. The PAT loses less accuracy than the GRU
but the same macro-F1: the classes that decay are the rarer ones, and the PAT's advantage does
not reach them. The unknown AUROC at K = 8 falls from 0.897 to 0.858. A fixed threshold needs
only 0.06–0.34 more packets at the end: **drift shows up in accuracy, not in packets read**,
which is why the controller had little to correct.

![Early vs late decay](../../results/summaries/figures/p5_early_late.svg)

*Figure 14. Accuracy at K = 5, 8 and 30 by week (SSL PAT). Early decisions do not decay
faster than late ones: the early-minus-late change is −0.3 ± 0.3 points, within noise.*

### 10.2 Label-free drift signals

![Drift signals](../../results/summaries/figures/p5_signals.svg)

*Figure 15. Weekly mean of four monitor signals, in standard deviations from their
validation reference (SSL PAT, static threshold, three seeds).*

![Spearman](../../results/summaries/figures/p5_spearman.svg)

*Figure 16. Spearman correlation of each signal's weekly mean with that week's macro-F1
(22 weeks, mean of three seeds).*

* **Strong signals.** Class-prior KL: −0.90 (SSL PAT), −0.91 (scratch), −0.85 (GRU).
  Next-packet NLL: −0.89 / −0.90 (PATs only).
* **Weak signals.** Mean K, reject rate and the controller's threshold.
* **Timing.** Macro-F1 first falls 3 points below the test weeks in week 37 or 38.
  Class-prior KL first alarms in week 38 in nine of nine runs: in the same week or one week
  after the drop, **not before**. Next-packet NLL, commit rate and reject rate alarm in weeks
  32–34, inside the test period. That may be real early detection, or a shift between the
  validation and test weeks.
* **Coverage.** The combined monitor warned and alarmed within the drift horizon for every
  seed in both modes (spec 012 criterion met).
* **Caveat.** There is no stationary stretch of data, so the false-alarm rate cannot be
  measured. With 22 trending weeks, any steady signal correlates with macro-F1. The ranking
  is useful; it is not proof of cause.

### 10.3 Cost

![Latency](../../results/summaries/figures/p5_latency.svg)

*Figure 17. CPU latency, batch 1, 4 threads (laptop: Intel, 10 cores, 24 GB, torch 2.14 CPU).*

| Model | Params | MFLOP / flow | Full flow ms (p95) | ms / flow at batch 64 | Streaming step ms | 30 steps ms |
|---|---|---|---|---|---|---|
| B2 CNN | 444,502 | 16.7 | 0.62 (0.95) | 0.106 | 0.623\* | 18.7 |
| B3 GRU | 730,390 | 43.6 | 2.03 (2.66) | 0.337 | 0.199 | 6.6 |
| PAT | 885,821 | 55.3 | **2.49** (3.30) | 0.345 | **1.652** | 53.8 |

\* The CNN cannot stream. Deciding after every packet costs a full pass per packet: 501 MFLOP
over a flow, nine times the PAT.

* **Met:** PAT full-flow latency ≤ 5 ms (2.49 ms) and parameters < 2 M (885,821).
* **Not met:** streaming step ≤ 1 ms (1.65 ms). The time goes to eager-PyTorch overhead on
  tiny tensors, not arithmetic: 1, 2 or 4 threads give the same step time.

**Observation cost at about 6 packets (SSL PAT).**

| Policy | Packets mean | Packets p95 | Time to decision ms | Share of flow duration | Accuracy % |
|---|---|---|---|---|---|
| Safe-Stop | 6.22 | 13.7 | 1,274 | 16.4% | 88.5 |
| P-ECHO | 6.22 | 15.0 | 1,423 | 18.3% | 89.1 |
| P-RL | 6.25 | 14.0 | 1,301 | 16.7% | 89.4 |
| P-CAPE | 7.38 | 28.7 | 2,523 | 32.4% | 86.8 |

A decision arrives after about 1.3 s of the flow's own time, 16–18% of its duration. At the
same mean packets, Safe-Stop decides about 10% earlier in flow time than P-ECHO. P-CAPE could
not be matched to 6 packets, so its row is not a like-for-like comparison.

---

## 11. System and demonstration

`python -m adl_etc.service` starts one local process, bound to 127.0.0.1 only. It:

* loads the production model bundle named by `results/models/production.json`;
* opens a SQLite store with one writer thread in WAL mode;
* serves the API and a web UI at `/`.

The live engine (`service/engine.py`) is torch-free. It streams packets through the same
`inference/policy.decide`, controller and drift monitor as the offline replay. The model sits
behind a `Scorer` interface.

| Measured | Value | Note |
|---|---|---|
| Live decisions vs offline replay | **0 of 400 real flows differ** | Each prefix is recomputed and rounded to the stored score dtype (`tests/service/test_bundle.py`) |
| Throughput with DB and API | ~300 packet events/s (~23 flows/s) | Spec 016's 5,000 events/s **not met**; needs batched KV-cache stepping |
| Replay back-pressure | queue held near 256 packets | Replays pace themselves to the engine |

**The web UI.**

* A story page explains the three calls.
* A console has five views:
  * **Monitor:** replay any D1 week packet by packet, or upload a PCAP.
  * **Flow inspector:** the top-3 guesses after each packet, confidence against the
    threshold, and the unknown score.
  * **Budget:** a manual or automatic target.
  * **Drift:** live signals and CUSUM levels.
  * **Experiments:** every pass bar.

The five-minute demo script is `docs/demo.md`. Live packet capture returns HTTP 501 (not
built). The planned Streamlit dashboard was replaced by this UI (correction S10).

---

## 12. Limitations

**Failed or untested acceptance criteria (specs 007–013, 016).** This list is complete.
Spec 021 requires it.

| Spec / H | Criterion | Status |
|---|---|---|
| 007 / H1 | ≥ 3 points at K = 5 | not met (+2.4) |
| 007 / H1 | ≥ 5 points with 10% labels | not met (one seed, default recipe) |
| 007 / H1 | ≥ 10% fewer packets at 85% target accuracy | not met (8.6%) |
| 007 / H1 | SSL beats masked-only SSL | **untested** (MPM never fine-tuned) |
| 007 / H5 | SSL halves the loss under 10% drop | not met (no difference) |
| 007 | NPP-only and PFC-only variants; pretraining seeds 1–2 | **untested** (all three fine-tuning seeds start from one pretrained checkpoint) |
| 008 | Tuned recipe at 10% and 1% labels | **untested** |
| 010 / H3 | Rejects unknowns ≥ 30% earlier than fixed K = 10 | not met (28.3% best) |
| 009 / H2 | Beats P-ECHO by ≥ 1.5 points at mean K 6; beats P-RL; largest Pareto area | not met |
| 011 / H4 | A static threshold drifts ≥ 15% | not met (data too mild) |
| 011 / H4 | No oscillation; strict settling ≤ 5 windows | not met |
| 012 | Drift-monitor false-alarm rate | **untested** (no stationary data) |
| 012 | Canary-accuracy alert; label-free adaptation | **not built** |
| 013 | PAT streaming step ≤ 1 ms | not met (1.65 ms) |
| 013 | ONNX Runtime and int8 numbers | **not built** |
| 016 | 5,000 packet events/s | not met (~300) |
| 016 | Live capture | **not built** (501) |

**Limits of the evidence.**

* **One dataset, mild drift.** Every headline number is from D1, with one 18-week drift
  stream. Cross-protocol (D2 QUIC) and cross-dataset (D3) evaluation were not done, so
  contribution C4 is narrower than first written.
* **Seeds.** Three seeds for the tuned pair and B3 only. B5, B2, the default recipe, the
  low-label runs and the ablations have one seed. **Spec 021's "three seeds for every main
  table row" is therefore not met.** B5 and B2 are one-seed rows (Appendix B).
* **One unknown draw.** The unknown AUROC is for one fixed draw of 30 applications.
* **Prior work.** CAPE-Net, FastFlow and 30pktTCNET were not reproduced. P-CAPE and P-RL are
  our versions of their decision rules on our backbone.
* **Paired bootstrap.** Only the tuned pair has a paired bootstrap; older evaluations
  predate per-flow predictions.
* **Validation numbers.** The low-label and default-scratch models have validation numbers
  only, and validation numbers are selection-biased. They appear only in ablation figures,
  labelled.
* **Timings.** All timings come from one laptop and vary by about 10% between rounds.
* **Sample.** D1 is a 3% uniform sample of the published dataset.

**Scope of the claims.** The system classifies web services and flags ones it has not seen.
It does not detect fraud, malware or attacks.

---

## 13. Conclusion and future work

**What the project can claim:**

1. A prefix-trained causal Transformer is the best early classifier tested on a year of real
   encrypted traffic. With the tuned recipe it beats a GRU at every prefix length (AUC_K 0.826
   vs 0.793, three seeds).
2. Prefix training makes the model about five times more robust to lost packets than a GRU,
   and that robustness does not come from self-supervision.
3. Self-supervised prefix-predictive pretraining reliably helps the first one to three
   packets (+6 to +7 points), but not beyond, and not more with fewer labels.
4. A prefix-conditioned unknown score is useful from the second packet, and checking for
   "unknown" before committing is the safer order at no cost in packets.
5. A feedback controller holds a packet budget within 5% over 18 weeks and recovers quickly
   from a target change.
6. Two label-free signals (class-prior shift and next-packet surprise) follow the real
   accuracy loss closely, but they do not warn before it.
7. The whole system runs on a laptop CPU, and live decisions equal the offline evaluation.

**What it must not claim:**

* that Safe-Stop is the most accurate stopping rule;
* that unknowns are rejected 30% earlier;
* that SSL causes robustness;
* that early prefixes decay faster;
* that any signal warns before an accuracy drop;
* anything about fraud detection.

**Future work** (`docs/future-work.md`):

* the experiments of Appendix B;
* a harsher drift stream or the QUIC dataset (FEP-5) to test the controller and the monitor
  where drift is large;
* stopping-rule changes chosen on fake unknowns in validation (FEP-9);
* a compiled streaming step, ONNX and int8 (FEP-10);
* label-free adaptation (FEP-3);
* finite-sample threshold guarantees with Learn-Then-Test (FEP-7);
* decisions across the many flows of one host (FEP-6).

---

## Appendix A: reproducibility

* **Code.** Branch `phase7` of this repository. Each run records its git commit, dirty flag,
  config hash, library versions and hardware in `run.json`. Training resume is bit-exact
  (data order and dropout derive from `(seed, epoch)`). Evaluation reports carry a content
  hash; Kaggle session 4 re-evaluated three seed-0 models and got identical hashes.
* **Runs.** `results/summaries/reproducibility.md` lists all 24 trained runs with session,
  kernel version, commit, config hash, torch version and GPU. All were trained on Kaggle T4
  GPUs from clean trees in four sessions (kernel v14–v17, about 20 GPU-hours). Phase 4 scored
  them in kernel v18; phase 5 replayed those scores on the laptop.
* **Tables.** `main_table.md` lists every run group's commit and config hashes.
* **Regenerate.**
  ```
  python scripts/make_report.py            # tables, figures, reproducibility table
  python scripts/make_report.py --pdf      # ... and docs/report/*.md -> results/report/*.pdf
  ```
  This needs `results/mlflow.db`, the pulled run folders under `results/`, and the `train`
  and `report` extras. `--skip-mlflow` rebuilds everything except the MLflow-backed tables.
* **Checkpoints.** All nine headline checkpoints are hash-verified locally and stored in the
  Kaggle dataset `adl-encrypted-traffic-checkpoints`.

## Appendix B: experiments planned but not run

Plan phase 7, Part A was **not run, by owner decision on 2026-11-29**, to finish the report
first. Each item below therefore stands as "not run", with what it would have answered
(spec 021 requirement 5).

| # | Experiment | Would answer | Est. GPU-h | Status |
|---|---|---|---|---|
| A1 | Tuned recipe at 10% labels, scratch and SSL, three seeds | H1's low-label criterion on the recommended recipe | ~1.5 | not run |
| A2 | B5 and B2, seeds 1–2, with robustness | Three seeds for every main-table row | ~4 | not run |
| A3 | `abl_noaug` retrained and robustness-tested | Augmentation vs prefix training as the cause of robustness | ~0.7 | not run |
| A4 | Masked-only (MPM) pretraining + tuned fine-tune | H1's comparison with conventional SSL | ~4 | not run |
| A5 | Tuned recipe at 1% labels | The full label-efficiency curve | ~0.5 | not run |
| A6 | 30pktTCNET public weights as a baseline | The closest metadata-only pretrained model | 0–1 | not run |

## Appendix C: glossary

| Term | Meaning |
|---|---|
| Flow | One connection (5-tuple); direction relative to the side that opened it |
| PPI | Per-packet information: inter-packet time, direction, size and push flag of the first 30 payload packets |
| K | Number of packets seen so far (1–30) |
| acc@K | Accuracy on known-class flows after K packets |
| AUC_K | Mean of acc@1 … acc@30 |
| k95 | First K at which accuracy reaches 95% of full-flow accuracy |
| macro-F1 | F1 averaged over classes equally |
| AUROC | Chance that an unknown flow scores as more unknown than a known one |
| ECE | Expected calibration error |
| SSL | Self-supervised learning (here NPP + PFC) |
| NPP / PFC | Next-packet prediction / prefix-to-flow contrastive alignment |
| Safe-Stop | Our stopping rule: commit when calibrated `p_safe` crosses a threshold; reject when the unknown score crosses its per-K threshold |
| P-ECHO / P-CAPE / P-RL | Confidence threshold / energy gate at fixed K / offline fitted-value policy, all on our backbone |
| Pareto area | Area under the accuracy-vs-mean-K front |
| CUSUM | Cumulative-sum change detector |
| Class-prior KL | How far the mix of committed classes in a window has moved from validation |

## References

1. X. Lin et al., "ET-BERT: A contextualized datagram representation with pre-training transformers for encrypted traffic classification," WWW 2022.
2. T. Wang et al., "NetMamba: Efficient network traffic classification via pre-training unidirectional Mamba," arXiv:2405.11449.
3. S. Guthula et al., "netFound: Foundation model for network security," arXiv:2310.17025.
4. CESNET, universal embedding of encrypted flows pretrained on QUIC domains (30pktTCNET), arXiv:2502.12930.
5. FlowCLIP, arXiv:2606.17746.
6. ECHO, early classification of network traffic, arXiv:2406.01852.
7. FastFlow, early flow classification with reinforcement learning, arXiv:2504.02174.
8. CAPE-Net, Research Square preprint rs-10360175/v1, August 2026.
9. J. Luxemburk, T. Čejka, "Fine-grained TLS services classification with reject option," arXiv:2202.11984.
10. J. Luxemburk et al., "CESNET-TLS-Year22: A year-spanning TLS network traffic dataset from backbone lines," *Scientific Data*, 2024.
11. M. Rußwurm et al., "End-to-end learned early classification of time series (ELECTS)," arXiv:1901.10681.
12. Stop&Hop, early classification of irregular time series, arXiv:2208.09795.
13. A. van den Oord et al., "Representation learning with contrastive predictive coding," arXiv:1807.03748.
14. A. K. Menon et al., "Long-tail learning via logit adjustment," ICLR 2021.

*Author lists marked "et al." and titles of preprints should be checked against the sources
in `docs/research-analysis.md` §10 before submission.*
