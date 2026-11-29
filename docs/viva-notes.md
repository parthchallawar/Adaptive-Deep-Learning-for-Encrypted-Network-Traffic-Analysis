# Viva notes: likely questions and short answers

Plan phase 7, Part D. Every number is from `docs/report/report.md`, which takes them from
`results/summaries/`. Answer the question that was asked, give the number, then name the
limit.

## About the problem

**Why metadata only? Why not decrypt or read the handshake?**
Decryption is not possible at an ISP and would raise privacy problems. TLS 1.3, ECH and QUIC
hide more of the handshake every year. Sizes, directions and timings stay visible whatever
the encryption, so a method built on them keeps working. It also keeps the model small
(0.89 M parameters).

**Why 30 packets?**
Two reasons. CESNET-TLS-Year22 stores the first 30 payload packets per flow, and the closest
related work (30pktTCNET, FlowCLIP, CAPE-Net) uses the same window. Most decisions happen
well before 30 anyway: k95 (the first K at 95% of full accuracy) is 8 for the SSL PAT.

**Why does "early" matter?**
An early decision lets the network act while the flow is still running, for example on
quality of service or blocking. It also caps the work done per flow. At about 6 packets a
decision arrives after about 1.3 s of the flow, 16% of its duration.

**What does "unknown" mean, and what does it not mean?**
It means "not one of the 150 services the model was trained on". It does **not** mean
malicious. The test is 30 real services held out of training. A new benign service and an
attack would both be "unknown", and the system cannot tell them apart.

## About the method

**Why a Transformer and not just a GRU?**
With causal attention, one pass gives a prediction after every packet, the same as a GRU.
Empirically it is better early (AUC_K 0.826 vs 0.793) and far more robust to lost packets
(−0.028 vs −0.151 at 10% drop). The price is a slower streaming step (1.65 ms vs 0.20 ms).

**What is the pretraining, in one sentence?**
Predict the next packet, and make a short prefix's representation pick out its own full flow
among thousands of others. No labels are needed.

**Why not just put a threshold on confidence?**
That is P-ECHO, and on this data it is *slightly better* than our learned Safe-Stop: 88.8% vs
88.1% at 6 packets. We report that. What our rule adds is the unknown check before
committing, which sends fewer unknown flows to a wrong name (44.8% vs 46.5%).

**How do you avoid tuning on the test set?**

* Every threshold, temperature, gain and Gaussian is fitted on validation weeks 27–30.
* Unknown validation flows are never used; a test enforces this.
* Pass bars were written in the specs before the runs.
* One metric was added after a result was seen (noise-robust settling). The report says so
  and gives both.

**How do you know the live service does what the experiments did?**
The service calls the same torch-free decision code. A slow test streams 400 real flows
through it and compares with the offline replay: 0 differ.

## About the results

**Did self-supervised pretraining work?**
Partly:

* +6.3 and +7.3 points after 1 and 3 packets, in every seed;
* +2.4 after 5 packets, short of the 3-point bar;
* no extra gain with fewer labels (one seed).

**Why did H5 fail?**
The SSL and scratch PATs are equally robust, in every seed. The robustness comes from training
on every prefix, with its light drop/jitter augmentation, not from pretraining. B5 (the same
architecture with neither) sits in between. Which of the two causes it is untested: that
experiment (A3) was not run.

**Your stopping rule lost. What is your contribution then?**

* The contribution is the whole anytime, open-world process and its evaluation protocol.
  Within it, the unknown-first order is the safer one.
* The negative result is itself useful: on calibrated scores, a confidence threshold is hard
  to beat.
* There are reasons Safe-Stop lost: it never stops before about packet 3, and its parts were
  not tuned on fake unknowns. These are listed as future work (FEP-9).

**Does the controller matter if a static threshold also holds the budget?**
On these 18 weeks, barely: the drift is mild and changes accuracy more than packet counts.
It matters when the target changes (6% error against 26%). A harsher drift stream would be
needed to test it properly.

**Can the drift monitor warn before accuracy drops?**
No. Class-prior KL alarms in the same week as a 3-point macro-F1 drop or one week after it.
It correlates well (Spearman −0.90). There is no stationary data, so its false-alarm rate is
unknown.

**How strong is the statistics?**

* Three seeds for the headline pair and the GRU, with a paired bootstrap per seed for SSL vs
  scratch (intervals of about ±0.2 points).
* One seed for B5, B2, the ablations and the low-label runs, labelled everywhere.
* The extra seeds (Part A) were not run.

**Is it fast enough?**
Yes for whole flows: 2.49 ms per flow on a laptop CPU (bar 5 ms). No for streaming: 1.65 ms
per step (bar 1 ms), because of framework overhead. The service handles about 300 packet
events/s against a spec target of 5,000.

## About scope and ethics

**Could this catch the payment-API fraud from your first slide?**
Not as built. It would need three things that do not exist here: an enrolment step on the
genuine client's traffic, examples of that traffic, and a test with attacker traffic
(`docs/future-work.md`, FEP-1). Proper keys (mutual TLS, signed requests) are the real fix.
The case is motivation only.

**Privacy?**
No payload is read and no IP, port, SNI or ASN reaches the model. The live service binds to
localhost only.

**What would you do with another month?**

* The six experiments of Appendix B (about 11 GPU-hours).
* A harsher drift stream or the QUIC dataset.
* A compiled streaming step.
* Stopping-rule changes chosen on fake unknowns in validation.
