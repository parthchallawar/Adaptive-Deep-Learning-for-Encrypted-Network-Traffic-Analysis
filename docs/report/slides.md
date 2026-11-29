# AnytimeETC: slide deck outline and speaker notes

Plan phase 7, Part D. There are 13 slides for a 12–15 minute talk, plus the 5-minute demo
(`docs/demo.md`). Figures are in `results/summaries/figures/` (run `python
scripts/make_report.py` to rebuild them). Each slide gives its headline, what is on it,
and what to say. Every number is from the report.

---

## Slide 1: A news headline

**On the slide.** The late-2026 reports of Indian lenders losing over Rs 65 crore to loan
commands sent from *trusted* cloud addresses. One line under it: "The firewall checked the
address. Nobody checked the behaviour."

**Say.** This is motivation only. My project does not detect fraud. It asks a narrower
question: what can we tell about an *encrypted* connection from its first few packets,
including "I don't know this one"?

---

## Slide 2: The problem

**On the slide.** A padlock over a flow of packets; the visible part is size, direction and
timing. Four needs: **early**, **open world** ("unknown"), **budget**, **drift**.

**Say.** We cannot read encrypted payloads, but we can see packet sizes and timings. A real
network needs an answer early, needs to admit when it doesn't know, has limited compute,
and its traffic changes every week.

---

## Slide 3: The idea in one picture

**On the slide.** A flow arriving packet by packet. After each packet: *name it*, *say
unknown*, or *wait*. A budget knob sets the average packets read, and a drift light watches
the weeks.

**Say.** One small model makes a decision after every packet, and the system controls how
long it waits on average.

---

## Slide 4: Data

**On the slide.**

* CESNET-TLS-Year22: a year of real backbone traffic.
* 12.5 M flows and 180 services.
* A timeline: train weeks 11–26, val 27–30, test 31–34, drift 35–52.
* 30 services hidden as "unknown".

**Say.**

* The splits follow time, so we never train on the future.
* Leakage rules are checked in code every time data is loaded.
* The unknown services are never used to fit anything.

---

## Slide 5: Method in three pictures

**On the slide.**

1. The **PAT**, a causal Transformer: one pass gives a prediction after every packet (0.89 M
   parameters).
2. **Pretraining without labels**: predict the next packet, and match a prefix to its whole
   flow.
3. **Deciding**: a calibrated "safe to commit" score, an "unknown" score, a PI controller,
   and a drift monitor.

**Say.** The same decision code runs in the offline experiments and in the live service.

---

## Slide 6: Result 1, early accuracy

**Figure.** `p3_acc_vs_k.svg`.

**Headline.** "Best early classifier tested: AUC_K 0.826 vs 0.793 for a GRU, 3 seeds."

**Say.**

* We are ahead at every packet count.
* Full-flow models win by 1–2 points at 30 packets but are 17–23 points behind at 5.
* The tuned recipe matters: the first recipe did *not* beat the GRU.

---

## Slide 7: Result 2, does pretraining help?

**Figure.** `p3_ssl_gain.svg`.

**Headline.** "+6 to +7 points after 1–3 packets, in every seed. Not at 5 packets."

**Say.** H1 is only partly supported. It also does not help more when labels are scarce.

---

## Slide 8: Result 3, robustness (the surprise)

**Figure.** `p3_robustness.svg`.

**Headline.** "Lose 10% of packets: the PAT loses a fifth of what the GRU loses."

**Say.**

* After 8 packets with 10% missing: 83% right against 66% for the GRU.
* It is *not* from pretraining: the scratch PAT is just as robust, so H5 fails.
* It comes from prefix training and its light augmentation. Which of the two is untested.

---

## Slide 9: Result 4, stopping and unknowns

**Figures.** `p4_pareto.svg` and `p4_auroc.svg`.

**Headline.** "Unknown AUROC 0.91 after 8 packets. Our stopping rule is *not* the most
accurate."

**Say.**

* A simple confidence threshold and a fitted-value policy beat Safe-Stop by about 1 point.
* What survives is safety: checking "unknown?" first sends fewer unknown flows to a wrong
  name, at no extra packets.
* We reject unknowns 28% earlier than a fixed checkpoint, short of our 30% bar.

---

## Slide 10: Result 5, budget and drift

**Figures.** `p4_controller.svg` and `p5_spearman.svg`.

**Headline.** "Budget held within 5% for 18 weeks. A label-free signal tracks the accuracy
loss (ρ = −0.90)."

**Say.**

* An honest caveat: a fixed threshold also held the budget, because this year's drift
  changes accuracy, not packet counts. The controller pays off when the target changes
  (6% error vs 26%).
* The drift signal fires *with* the drop, not before it.

---

## Slide 11: Demo

**On the slide.** A screenshot of the console, then switch to the live demo
(`docs/demo.md`, 5 minutes): replay a week, inspect a flow, turn the budget knob, open the
drift view.

**Say.** Live decisions equal the offline results exactly (0 of 400 flows differ). It runs
on this laptop at about 300 packet events per second.

---

## Slide 12: Limits

* One dataset with mild drift; no QUIC or cross-dataset test.
* Three seeds only for the main pair and the GRU; one seed for the other baselines.
* Prior methods re-implemented on our backbone, not reproduced.
* The streaming step is 1.65 ms (bar 1 ms); the service does about 300 events/s (spec
  5,000).
* No false-alarm rate for the drift monitor (no stable data).

**Say.** Every failed pass bar is in the report's limitations table.

---

## Slide 13: Conclusion and future work

**Claims.**

1. Prefix training: best early accuracy and about 5× robustness.
2. SSL helps the first 1–3 packets.
3. Unknown-first is the safer order.
4. The budget is held.
5. Label-free signals track decay.

**Next.**

* The six experiments not yet run (Appendix B).
* A harsher drift stream or QUIC data.
* A faster streaming step.
* Label-free adaptation.

---

## Rehearsal checklist (owner)

- [ ] Rebuild the figures: `python scripts/make_report.py --skip-mlflow`.
- [ ] Demo run-through 1, timed (phase-6 exit criterion 2).
- [ ] Demo run-through 2, timed.
- [ ] Full talk, timed, under 15 minutes.
- [ ] Read `docs/viva-notes.md` once more.
