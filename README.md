# Multi-View Neural Networks for Detecting and Preventing Header Forgery in IoT and 5G Traffic

Code, supplementary material and raw results for the paper of the same name (under review at AINA 2027).

> **One rule: headers may convict a flow, but never acquit it.**
> A flow is declared benign only when neural models that *cannot see* the bytes a sender can rewrite agree with the full model. The same blind evidence drives graded prevention: **allow**, **restrict** or **block**.

<p align="center">
  <img src="figures/pipeline.png" alt="Detection and prevention pipeline" width="100%">
</p>

## The problem

Neural classifiers that read raw packet bytes report about 99% accuracy on traffic benchmarks, yet they read header fields (IP identification, TTL, TCP window, sequence-number origins, PFCP and GTP-U fields) that a sender chooses freely. On nine IoT, malware and 5G datasets, forging only those fields lets malware clear a MobileNetV2 flow classifier in up to 100% of the flows it detected before the forgery.

## The idea: Bounded-Acquittal Gate (BAG)

Each flow is its first five packets, 320 bytes each (80 header + 240 payload), shown to the models as a 40 x 40 grey image. Three members look at three views of it:

| Member | Sees | Role |
|---|---|---|
| **F**, full model | the recorded flow image (MobileNetV2) | accurate, but forgeable |
| **B**, blind model | the same image with every sender-editable byte zeroed | cannot be moved by header forgery |
| **C**, length model | packet and payload lengths (XGBoost) | cannot be moved by header forgery |

A flow is **cleared** only if F, B and C all agree it is benign. Because B and C never read the editable bytes, forging them cannot make BAG clear more malware than the blind pair already clears (Proposition 1). The price of this bound is the benign recall any blind rule can keep, which Proposition 2 gives as a fractional knapsack.

**Prevention.** From the blind score `s = min(P_B(malware), P_C(malware))`: allow if BAG clears the flow; block if `s >= tau`; restrict (rate-limit, mirror) otherwise. `tau` is certified so that the false-block rate has a Clopper-Pearson upper bound of at most 1%.

Extensions in the paper: a canonical reassembled view and a scan detector (closing packet-reshaping attacks), certified site adaptation from a benign-only capture, and an optional tiered inference path.

## Headline results

| | Result |
|---|---|
| Header forgery against the full model F | clears 62-100% of detected malware on 7 of 9 datasets |
| BAG forged clearance | at most 5.99% in any of 84 (dataset, seed, attack) cells; 0 bound exceedances |
| Certified forged clearance (Theorem 1) | 0.02-4.03% at 95% confidence against any header forger; BAG's benign recall is within 0.0-4.0 points of the ceiling of any rule blind to the editable bytes |
| Packet duplication on 5G-NIDD | malware cleared falls from 22.3% to 0.25% at 98.6% benign recall |
| Certified site adaptation | +8 to +41 points of benign recall on unseen hosts, blind miss at most 1% in 50 of 51 cells |
| Graded enforcement | blocks 99.0-99.9% of malware on 7 of 10 datasets with 0-0.30% of benign flows blocked |

**What the guarantee does not cover** (all measured and reported in the paper): decoy-prefix attackers, and a sender who also edits packet lengths against the blind members (the blind pair then clears up to 100% on 5GAD-2022). Training F on header rewrites is a strong empirical baseline, but it still clears 43-100% of malware once lengths are matched; a learned (logistic) fusion of F, B and C matches BAG on 5 of 8 datasets but fails on IoT-23 and TII-SSRC-23, because only the AND rule carries the bound.

<p align="center">
  <img src="figures/results.png" alt="Results" width="70%">
</p>

## Repository layout

```
code/bi/            experiments: training (run.py), BAG members, attacks, certification, enforcement
  run.py            train F / B / C variants (--loss ce | mask | ..., --blind, --view)
  q_enf.py          graded enforcement and certified tau
  q_replay.py       packet-level replay on raw 5G-NIDD captures
  q_replay_gad.py   replay on 5GAD-2022
  q_blindatk.py     length-editing attack against the blind members
  q_occl.py         per-byte occlusion of F and B
  q_fusion.py       learned-fusion baseline
code/fiveg/         flow assembly and dataset builders (5G-NIDD, 5GAD-2022, PFCP, SAGE-5GC)
code/*.sh           the experiment drivers used for the runs reported in the paper
code/make_fig_results.py   regenerates the results figure from results/
results/            raw result JSON files for the experiments added for this paper
supplementary/      Tables S1-S12 (PDF)
figures/            figures used in this README
requirements.lock   Python environment used
```

## Reproducing

1. Install the environment: `pip install -r requirements.lock` (Python 3.10, PyTorch, XGBoost, scikit-learn, dpkt).
2. Download the public datasets listed below and place them under `$CNS_OUT/data` (default `~/sud/cns`); `code/fiveg/` converts raw captures into flow images.
3. Train the members, for example:
   ```bash
   python code/bi/run.py --run iot23 --loss ce   --seed 6            # F
   python code/bi/run.py --run iot23 --loss mask --seed 6            # B (zeroed editable bytes)
   ```
4. Run an experiment, for example `python code/bi/q_enf.py --run iot23 --seed 6` or the drivers in `code/*.sh`.

Datasets are **not** redistributed here. Trained weights are not included.

## Data

IoT-23, CICIoT2022, Stratosphere MCFP, TII-SSRC-23, USTC-TFC2016, 5GAD-2022 (Idaho National Laboratory), 5G-NIDD (University of Oulu), a PFCP intrusion detection dataset and the PFCP windows of SAGE-5GC. Please obtain each from its original source and respect its license.

## Authors

- Sudarshan Sudhakar ([ORCID 0009-0004-8570-4046](https://orcid.org/0009-0004-8570-4046))
- Deetya Ashish Mehta ([ORCID 0009-0009-0275-538X](https://orcid.org/0009-0009-0275-538X))
- Bhale Pradeepkumar Gajendra ([ORCID 0000-0002-1699-966X](https://orcid.org/0000-0002-1699-966X))

Department of Computer Science and Engineering, Indian Institute of Information Technology, Design and Manufacturing (IIITDM) Kancheepuram, Chennai, India.

## Citation

The paper is under review; a citation entry will be added after the decision. Until then please cite this repository.

## License

Code is released under the MIT License (see `LICENSE`). The supplementary PDF and figures accompany the paper under review and are shared for review and reproduction.
