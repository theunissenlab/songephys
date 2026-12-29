# Guide: building an app for Claude's first-pass spike-sort curation

This guide is for an agent building an app that reproduces the first-pass curation done by hand
(Claude + scratch scripts) on the Sapp42m sites. The app takes an uncurated Kilosort 4 output and
writes a **suggested** label, action and note for every unit. It writes them as extra columns that
phy shows next to its own, so a person reviews the suggestions in phy rather than starting from
scratch.

The reference implementation is a set of scratch scripts in
`E:/Analysis/AIV/Sapp42m/claude_scripts/labelling_site4b/` (`unit_qc.py`, `unit_qc2.py`,
`unit_split.py`, `unit_merge3.py`, `unit_feat.py`, `unit_label.py`, `ccg2.py`, `unit_sheet.py`,
`write_phy.py`). Every rule below is taken from them. Read them alongside this guide; turn them into
a module, don't copy them as they are (hard-coded paths, channel counts and unit ids).

---

## 1. What the app must and must not do

**Must**
- Take a Kilosort 4 output dir (`<site>/<ksdir>`) and the site it belongs to.
- Compute per-unit metrics, label every unit `good` / `mua` / `noise` / `unsure`, and suggest
  merges, duplicates and splits.
- Write `cluster_claude_label.tsv`, `cluster_claude_action.tsv` and `cluster_claude_note.tsv` into
  the Kilosort dir. Each is two tab-separated columns, `cluster_id` and `claude_<col>`, with one row
  per cluster in `spike_clusters.npy`.
- Save its metrics and figures so a person can see *why* each label was given.
- Show the cases that needed a human decision in the manual curation (section 6) as review queues,
  rather than deciding them silently.

**Must not**
- Write or change phy's own files: `cluster_group.tsv`, `spike_clusters.npy`, `cluster_info.tsv`,
  `.phy/`. The user curates those.
- Merge or split anything. Merges and splits are suggestions in `claude_action` only.
- Overwrite existing `cluster_claude_*.tsv` files without an explicit `--overwrite`. Better: keep
  the old ones with a timestamp.

**Suggested shape**
- A module `songephys/postprocess/auto_curate.py` (siblings `merge_check.py` and
  `stim_spike_check.py` already do related checks; reuse them where they overlap).
- A CLI command in `songephys/cli.py`, e.g. `auto-curate <site_dir> -d <ksdir>`.
- An HTML or PNG report.
- Optional later: a phy plugin that shows the review queues.

---

## 2. Inputs

From the Kilosort dir:
- `spike_times.npy`, `spike_clusters.npy`, `amplitudes.npy`
- `channel_positions.npy`, `channel_map.npy`
- `similar_templates.npy`, `pc_features.npy`
- `cluster_KSLabel.tsv`, `cluster_ContamPct.tsv`
- `params.py`, whose `dat_path` gives the site binary
- `events.csv`, which the pipeline writes into the Kilosort dir. Stim pulses are rows with
  `event == 'stim'`, giving `sample` and `polarity`.

Binary and sorter facts:
- The binary is int16, `n_channels` columns, 0.195 uV per count, 30 kHz, already blanked around
  stim pulses and band-passed. Get the channel count from `params.py` (`n_channels_dat`) or
  `raw/<site>_info.json`. **Don't hard-code it**: it was 89 at site 3 and 82 at site 4, because of
  switched-off and bad channels.
- The scripts assume an **uncurated** Kilosort output, where cluster id == template index (asserted
  in `unit_qc2.py`). After phy has changed anything, templates and clusters no longer line up:
  either refuse to run, or map through `spike_templates.npy`.

Probe facts:
- The probes are linear with a 20 um pitch, and some sites are missing (switched off or bad). The
  drift-shift waveform comparison (4.3) builds a full 20 um grid and masks the missing sites.
- y = 0 is the ventral tip.

---

## 3. Per-unit metrics (stage 1, `unit_qc.py`)

For each cluster, with spike times `t` (samples) and `T` the recording length in samples:

**Spike counts and violations**
- `n_spikes`, `fr_hz`.
- `v15` / `v05`: ISIs under 1.5 / 0.5 ms.
- `rpv_ratio = v15 / (2 * 1.5ms*FS * n^2 / T)`: observed over Poisson-expected violations.
- `presence`: the fraction of 10-min bins that contain spikes.

**ACG**
- One-sided, 0–50 ms in 0.5 ms bins, from up to 200k reference spikes, self-count removed, scaled
  back to all spikes.
- `isih`: the ISI histogram, 0–100 ms in 0.5 ms bins.

**Stim locking**
- Spikes 2–4 ms and 4–10 ms after each pulse, giving `stim_2_4_n`, `stim_4_10_n`, and each count's
  ratio to Poisson.

**Mean waveform**
- Take up to 200 random spikes. Exclude spikes from 0 to 12 ms after a pulse and up to 4 ms before
  one, unless fewer than 20 remain, in which case use all spikes.
- Read 30 samples before to 60 after (90 samples), with a 90-sample margin each side.
- Filter: 300 Hz 3rd-order Butterworth high-pass with `sosfiltfilt`. Crop, scale to uV, subtract the
  median across channels (CAR), then average.

**Waveform shape on the peak channel** (the channel with the largest peak-to-peak)
- `ptp_uv`, `trough_uv`, `peak_uv`.
- `negative`: whether |trough| ≥ peak.
- `t2p_ms` (trough to opposite peak) and `halfwidth_ms`.
- `snr`: ptp over the robust SD of single-spike residuals in the first 10 samples.

**Consistency and spread**
- `consistency`: the median correlation of single spikes with the mean, on the peak channel plus
  the nearest channels within 80 um (up to 7).
- `footprint_ch`: channels with ptp > 30% of the peak's. `span_um`: their y extent.

**Spike-likeness**
- `centre_frac`: the share of the peak-channel waveform's energy within −8…+20 samples of the
  alignment point.
- `lobes`: the number of sign changes among samples above 25% of the maximum |w|.

**Kilosort amplitude:** `ks_amp_median`.

Save `metrics.csv`, plus `waveforms.npz` with `cids`, `wf` (units × 90 × channels), `acg`, `isih`
and `pos`.

**Refractoriness features** (`unit_feat.py`), computed from the ACG:
- `cen` = mean of bins 0–2 (0–1.5 ms).
- `sh` (shoulder) = the larger of:
  - the mean of bins 20–99 (10–50 ms);
  - the largest 10-bin (5 ms) window mean starting at bins 5, 10, …, 90.
- **`ref = cen / sh`** is the "ACG ratio" used everywhere. It is near 0 for a refractory unit and
  near 1 or above for none.
- `exp_c = 3 * sh` is the count expected in the first 1.5 ms if the unit were not refractory. When
  it is below 10 there are too few spikes to judge.

The shoulder takes the larger of the long-lag mean and the busiest 5 ms window, so units whose ACG
has a pronounced peak are compared against that peak. Site 4's busy layer (y 380–660 um) has
tonic units firing 15–50 Hz with an ACG peak near 30 ms. Keep this definition so ratios stay
comparable with the existing labels.

---

## 4. Rules

### 4.1 Unit labels (`unit_label.py`, applied in this order)

First set `isi` = bad if ref > 0.25, fair if ref > 0.1, otherwise ok.

**Noise** if any of these hold (all reasons are recorded in the note):
1. `ptp_uv > 1000`: huge amplitude artefact.
2. `stim_2_4_n / n_spikes > 0.05`: "X% of spikes 2–4 ms after stim". (Section 6 says when this is
   wrong.)
3. `consistency < 0.2`: no consistent waveform.
4. Not `negative` and isi ≠ ok: positive-going waveform with a poor ISI. (Section 6 again.)
5. `lobes >= 4`, or (`centre_frac < 0.6` and isi = bad): waveform not spike-shaped.

Otherwise, the first of these that applies:

| Label | Condition | Note |
|---|---|---|
| unsure | `exp_c < 10` | "too few spikes to judge ISI (n=…)" |
| mua | isi = bad | "no refractory period (ACG ratio …)" |
| mua | isi = fair | "partly refractory (ACG ratio …)" |
| mua | `ptp_uv < 40` | "ISI ok but only … uV" |
| good | anything else | "ACG ratio …" |

**Bursting units (Neuropixels / multi-shank probes only, `burst_rule`).** The 0-1.5 ms window counts bursts as
violations: many avian auditory neurons fire again 0.8-1.5 ms after a spike. A unit whose ISI is fair or bad is
still good when its ACG rate at 0.3-0.7 ms is at most 0.25 of its own peak (0.7-10 ms, or the 10-50 ms mean if
larger) and its SNR is at least 5.5. Between 0.15 and 0.25 it goes to review. Set on one site (Steel34f 261222, 77
hand labels). It cannot tell one burster from two bursters mixed together, so check the amplitude over time.

### 4.2 Merge candidates, first pass (`unit_qc2.py`, `unit_split.py`)

- For each unit, take up to 7 neighbours from `similar_templates.npy` with similarity ≥ 0.5.
- Drop pairs whose peak y is more than 100 um apart.
- Waveform correlation: on the channels where either unit has ptp > 30% of its maximum, the best
  correlation over lags of ±4 samples. Keep the pair if it is ≥ 0.8.
- For each pair, record:
  - CCG dip: CCG within ±1.5 ms over its 10–30 ms shoulder;
  - merged `rpv`;
  - time correlation of 10-min spike counts;
  - for pairs with waveform correlation > 0.85, the ACG ratio of each unit and of the merged train.

### 4.3 Merge candidates, drift-aware test (`unit_merge3.py`)

This is the one that actually decided merges.

**Which pairs:** |Δy| ≤ 40 um and both units ≥ 100 spikes.

**Waveform match**, `max(r0, rs) ≥ 0.9`:
- `r0` is the correlation as above.
- `rs` is the best correlation after shifting B along the probe by −2…+2 rows (20 um each) on the
  full grid, using only sites present in both after the shift. This catches the same neuron seen
  20–40 um apart after drift.

**Activity over time:** per-minute counts. `tc` is the correlation of 10-minute sums.

**Cross-refractory test**
1. Find how far both ACGs stay suppressed, below 0.35 × their mean beyond 20 ms, counting from bin 3
   (1.5 ms). Call the end of that run `hi` ms.
2. Restrict both trains to minutes where both units are active (≥ 15% of their own 95th-percentile
   minute rate).
3. Compute the CCG (±50 ms, 0.5 ms bins).
4. `obs` = counts at 1.5 < |lag| < hi. `exp` = baseline (mean at |lag| > 20 ms) × the number of
   bins.
5. `score = obs / exp`.

**Reading it:**

| Situation | Meaning |
|---|---|
| `exp ≥ 8` and `score < 0.6` | Same neuron split in two: suggest merge. |
| Score near 1 | Different neurons. |
| `exp < 8` and `tc < -0.3` | Hand-off: one unit stops as the other starts. The test can't run; go to 4.4. |

### 4.4 Pair check that settled each case (`ccg2.py`)

For each candidate pair, compute:
- **`dup`**: the fraction of the smaller unit's spikes with a spike of the other within ±0.5 ms.
- **`ref`**: CCG counts at 0.5–1.5 ms (both sides, per ms) over the per-ms baseline at 5–20 ms.
- **Activity strips**: 20-min bin counts for each unit, to see overlap.

Decisions:

| Pattern | Action |
|---|---|
| dup ≥ ~0.9 | **Duplicate.** The smaller unit is noise, with action `duplicate of <big>` and the note "second detections … leave out, do not merge". Seen as old 64/67 and new 62/66 at site 4, and 9/5 and 11/3 at site 3. |
| Both active together and ref ≈ 0 | Same neuron: action `merge <other>` on both. |
| Both active together and ref ≈ 0.9–1.2 | Different neurons: no merge, even with r ≥ 0.95. This was the common case in site 4's busy layer. |
| Hand-off, same amplitude, ≤ 20 um apart | `merge` (site 4: 5+6, which were 6+7 in the old sort). |
| Hand-off with a big amplitude change, or one unit not refractory | `merge?` with the amplitudes in the note (site 4: 66+67, 486 → 212 uV). |
| Hand-off on a unit with few spikes | `merge?` (site 4: 211+212). |
| One unit is mua (not refractory) | Don't merge it into a good unit; say so in the note. |

### 4.5 Split candidates (`unit_split.py`)

For units with ≥ 1000 spikes:
1. Sample up to 24 runs of 500 consecutive spikes spread over the session.
2. Take a 5-component PCA of Kilosort's `pc_features` and fit a 2-component Gaussian mixture.
3. Compute:
   - the smaller component's weight;
   - `dprime` along the discriminant axis;
   - `valley`: the histogram minimum between the medians over the smaller of the two modes;
   - `x_ref` and `x_exp`: the cross-refractoriness of the two sub-clusters within each run, as
     above;
   - `frac_sd`: the SD across runs of the sub-cluster fraction;
   - `time_corr`: how that fraction trends with time;
   - `amp_ratio`.

Flag `split?` when all of these hold: valley < 0.35, dprime > 4, x_ref > 0.4, x_exp ≥ 8,
frac_sd < 0.35, ptp > 50 uV, footprint ≤ 20 channels and the label isn't noise.

When |time_corr| is above about 0.3, the sub-clusters differ mostly over time. That's usually slow
amplitude drift of one neuron: note it as low priority, as was done for site 4.

---

## 5. Outputs

**TSVs**
- `cluster_claude_label.tsv`: good / mua / noise / unsure.
- `cluster_claude_action.tsv`: comma-joined `merge N`, `merge? N`, `duplicate of N`, `split?`, or
  empty.
- `cluster_claude_note.tsv`: `; `-joined reasons with the numbers in them ("ACG ratio 0.08", "6
  stops as 5 starts (~3 h)…"). The note is what makes a label quick to accept or reject in phy, so
  always include the numbers.

**Contact sheets** (`unit_sheet.py`): 4 units per row, 3 panels per unit:
- waveform on the 12 nearest channels by y, peak channel in red;
- ISI histogram 0–20 ms with the bins under 1.5 ms in red;
- ACG 0–50 ms;
- titled with id, uV, y and footprint.

Make one sheet each for noise, a random sample of good, and "misc" (split candidates, and units
Kilosort called mua that the rules called good). These are how the rules were checked by eye. Keep
them in the app.

**Report**
- A crosstab of the app's labels against Kilosort's labels.
- Counts per label.
- Good units by depth band.
- The action list.
- The review queues (section 6).

**Metrics:** `metrics.csv`, `merge_pairs*.csv`, `merge3.csv`, `splits.csv` in `<ksdir>/claude_qc/`
(the scripts used a `qc/` folder next to themselves).

---

## 6. Where the rules were wrong (needs human review)

These are the calls that changed a rule's label during manual curation. The app should list each
case with its evidence, as a "review" flag in the note and a queue in the report, rather than
silently applying the rule.

1. **Large positive-going units.**
   - Rule 4 calls them noise. At site 4, units of 146–220 uV in the busy layer (old 47, 52, 60, 63,
     82, 86; new 46, 52, 56, 63, 82) are positive-going, have the layer's rhythmic ACG, and show an
     excess of short intervals that may be double detections.
   - They were relabelled **mua**.
   - Suggested rule: positive-going, ptp > 100 uV, footprint ≤ 6 channels and an ACG peak at
     10–50 ms means mua plus a review flag, not noise.
   - A small clean biphasic unit with a positive first phase and fair ISI (old 141, 46 uV) was also
     relabelled mua.
2. **Stim-locked units.**
   - Rule 2 calls anything with > 5% of spikes 2–4 ms after a pulse noise. That's right for
     artefact left at the edge of the blank, but would also throw away a real evoked or antidromic
     spike.
   - For each such unit, report the latency percentiles (10/50/90), how many pulses it follows, the
     polarity split and the peak channel/y.
   - Artefact sits at 1.8–2.9 ms, mostly after + pulses, on dorsal channels or at the blank edge
     (new 133, 134, 137, 141, 219).
   - A real evoked spike seen at site 4 fires at 3.1–3.4 ms on every pulse with about 0.4 ms
     jitter. Kilosort did not give it a unit: it is spread over many mua units.
   - The app could also flag units that collect a consistent evoked spike, as a "has stim-evoked
     spikes" note.
3. **Too few spikes but large and clean** (unsure). Leave these as unsure with n in the note. A
   person decides.
4. **Refractory but odd.** Examples: a broad shallow wave, or a wide double trough with most
   intervals at 1–2 ms (burster or sorting error). These were set to unsure by hand at site 3
   (units 103, 131, 149, 151 and 75). A rule could be: good by ISI but halfwidth or t2p well beyond
   the rest of the site, then unsure plus review.
5. **Waveform "not spike-shaped" on Kilosort-good units** (site 4 old 5 / new 3: smooth slow wave,
   ACG rising to 50 ms). Noise was right, but every Kilosort-good unit the app calls noise belongs
   in a review queue.

---

## 7. Validating the app

- **Against the manual run.** Run the app on `ks4_261218b` (site 4) and `ks4_261216_nb5` (site 3)
  and diff against the existing `cluster_claude_*.tsv` files there:
  - site 4 `ks4_261218b`: 66 good, 104 mua, 48 noise, 6 unsure;
  - site 3 `ks4_261216_nb5`: 19 good, 94 mua, 55 noise, 15 unsure.
  The differences should all be section 6 overrides.
- **Against the user's curation.** Sites 1 (`ks4_261207`) and 2 (`ks4_261214`) were curated in phy
  by the user (`cluster_group.tsv`). Report agreement, e.g. the share of the user's good units the
  app calls good, and of the user's noise the app calls noise. Treat the user's curation as ground
  truth when tuning thresholds.
  - The user's curation changes cluster ids (merges and splits), so compare spike by spike or only
    on unchanged clusters.
- **Unit tests** on synthetic spike trains:
  - a refractory Poisson-with-dead-time train vs a plain Poisson train (ACG ratio);
  - a duplicate made from the same spikes with 0.2 ms jitter (dup ≈ 1);
  - two trains with a hand-off;
  - a stim-locked train.

---

## 8. Practical notes

- **Speed.** Stage 1 took about 3 min for 249 units and 41M spikes. The merge and split stages take
  under a minute each. Subsample spikes for ACGs (≤ 200k) and CCGs (≤ 50k), as the scripts do.
- **Reading the binary.** The site binary is over 100 GB. Read only the spike snippets through
  `np.memmap`. While phy has the binary open, Windows locks it against moving or deleting, but
  reading is fine.
- **Stim edge cases.** Waveforms must leave out spikes near pulses, because the blank zeroes part of
  the waveform. Without stim (`events.csv` missing or no stim rows), all stim features are 0.
- **Labels are site-relative in places.** The 40 uV mua cut-off and the 0.1/0.25 ACG-ratio
  cut-offs worked for these H13/H15 Intan sites. Make every threshold a parameter, with these
  values as defaults, and write the values used into the report.
- **phy.** phy shows any `cluster_*.tsv` as a column, so the `claude_` prefix keeps these apart from
  the user's `group`. The user filters with them in phy's cluster view (e.g. `claude_label ==
  'noise'`).
