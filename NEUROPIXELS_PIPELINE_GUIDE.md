# Guide: from a SpikeGLX recording to a sorted NWB, rastermap and call responses

For an agent (or person) setting up a new Neuropixels recording in songephys. It was written on 2026-12-22 from the code
and from the three Kiwi62-f RA sessions, on the Windows analysis machine. Placeholders are in `<angle brackets>`.

Related files: `NWB_SCHEMA_NPX.md` (everything in the NWB), `HANDOFF_Kiwi62f_RA.md` (a worked example with results),
`songephys/npx/config.py` (all defaults).

## 1. The short version

```
raw SpikeGLX run
  -> site_config.yaml            you write this (section 4)
  -> npx-sort                    CatGT -> Kilosort 4 -> spike times on the NI clock -> events.csv
  -> npx-gen-nwb --no-units      NWB with microphones and TTLs; the user can start segmenting now
  -> phy                         the USER curates
  -> soundsep                    the USER segments calls/song, saved into the NWB
  -> npx-add-units               sorted units into the NWB
  -> rastermap_session.py        <session>_rastermap.npz, shown under soundsep's spectrograms
  -> notebooks 01 -> 02 -> 03    load segments, cluster call types, unit responses
```

Phy and soundsep can be done in either order. `npx-gen-nwb --no-units` doesn't need the sort, only CatGT's output (it
runs CatGT if that is missing).

**Five things that go wrong silently:**
1. **The pipeline commands exit with code 0 even when a step fails.** Look for `This progress looks :)` in the log; `:(`
   means failure.
2. **Finished steps are skipped because their output files exist**, even if you changed the config since (section 9).
3. **Your `ni` maps are merged with the defaults, not swapped for them.** Unnamed default lines keep NCAF-rig names (section 4).
4. **Opening an NWB while soundsep is saving it can destroy it.** This truncated a 12 GB file (section 7).
5. **`create-site`, `gen-nwb` and `sort-singlesite` are for Intan recordings.** For SpikeGLX use only the `npx-*` commands.

## 2. Rules for working with this user

- Commit only when asked. Never push unless asked.
- **Use only the user's soundsep segments.** Don't run call detection unless they ask for it.
- Use phy "good" units. If a sort isn't curated yet, ask before using Kilosort's own labels, and say so with every result.
- Never edit phy's files (`cluster_group.tsv`, `spike_clusters.npy`, `.phy/`). Don't curate for the user.
- Raw data is read-only. Don't delete sorts, backups or raw copies without asking.
- Before any write to an NWB: ask the user to close it in soundsep, then make a backup copy.
- Stop only programs you started.
- `notebooks/` is git-ignored, so git can't restore it. Change notebooks in place; never run `_build_notebooks.py --force`.
- Don't guess the wiring, brain coordinates or which microphone belongs to which bird. Read the notes, then ask.

## 3. Environment

| | |
|---|---|
| songephys Python | `C:\Users\Latho\miniconda3\envs\songephys\python.exe` (Kilosort 4.1.7, rastermap 1.0, phy 2.1.0) |
| soundsep | conda env `soundsep`, repo `G:\Code\soundsep2` |
| CatGT / TPrime | `C:\Users\Latho\Documents\Spikeglx_tools\CatGT-win\CatGT.exe`, `...\TPrime-win\` |
| Tests | no pytest: `python -m unittest tests.test_npx_blank tests.test_npx_events` |

The commands below are for **Git Bash**, run from `G:\Code\songephys`. Start with this, because a bare `python` isn't on the PATH:

```bash
export PYTHONIOENCODING=utf8 PATH="/c/Users/Latho/miniconda3/envs/songephys:/c/Users/Latho/miniconda3/envs/songephys/Scripts:$PATH"
```

Write paths in commands with forward slashes (`E:/Analysis/...`). Backslashes are fine inside the YAML and in `r'...'` strings.
In PowerShell, read logs with care: its redirects can produce UTF-16 files that `grep` can't search.

On a machine other than this one, set `catgt.path` and, if used, `tprime.path`. Their defaults point at a Linux machine.

**Time and space**, for a 60-minute, 384-channel recording (82 GB raw):

| Step | Time | Disk |
|---|---|---|
| CatGT | ~22 min | a filtered copy the size of the raw file |
| Kilosort 4 (RTX 5090) | ~26 min, plus ~3 min for figures | ~5 GB |
| `npx-gen-nwb --no-units` | under 1 min | ~150 MB |
| `npx-add-units` | a few minutes | ~150 MB |
| Stim blanking (optional) | extra | **another** copy the size of the raw file |

Run `npx-sort` in the background and log it. Don't run two sorts at once: they share the GPU.

## 4. Set up the project and site

### 4.1 Look at the recording first

SpikeGLX writes this. The **session name is the run name without `_g0`**:

```
<raw_dir>\<session>_g0\
    <session>_g0_t0.nidq.bin / .meta            microphones + digital lines
    <session>_g0_imec0\<session>_g0_t0.imec0.ap.bin / .meta
    *.txt                                       the user's notes: read them all
```

Read every notes file for the wiring, bird names, depth, stim times and anything that broke. Then save this as a script and run
it on the run folder:

```python
# preflight.py <run folder>: what was recorded, and which lines are active
import glob, os, shutil, sys
import numpy as np
from songephys.npx.spikeglx import (decode_bits, memmap_bin, n_samples, ni_channel_counts,
                                    ni_digital_word_index, ni_volts_per_bit, read_meta, sample_rate)
run = sys.argv[1]
ni_files = sorted(glob.glob(os.path.join(run, '*.nidq.bin')))
ap_files = sorted(glob.glob(os.path.join(run, '*_imec*', '*.ap.bin')))
print(len(ni_files), 'NI file(s),', len(ap_files), 'probe file(s)')
print('notes:', [os.path.basename(p) for p in glob.glob(os.path.join(run, '*.txt'))])
m = read_meta(ni_files[0]); fs = sample_rate(m); x = memmap_bin(ni_files[0], m)
xa = sum(ni_channel_counts(m)[:3])
print('NI: %.2f Hz, %.1f s, %d analog channels, started %s' % (fs, n_samples(m) / fs, xa, m['fileCreateTime']))
print('sync: line %s (type %s; must be 0 = digital)' % (m['syncNiChan'], m['syncNiChanType']))
for c in range(xa):
    y = x[:int(60 * fs), c] * ni_volts_per_bit(m, c)
    print('  analog %d: s.d. %.5f V in the first minute' % (c, y.std()))
word = np.ascontiguousarray(x[:, ni_digital_word_index(m)])
for line in range(8):
    t = np.flatnonzero(np.diff(decode_bits(word, line).astype(np.int8)) == 1) / fs
    print('  digital line %d: %d pulses%s' % (line, len(t), ', first %.2f s, last %.2f s' % (t[0], t[-1]) if len(t) else ''))
for p in ap_files:
    a = read_meta(p)
    print(os.path.basename(p), a.get('imDatPrb_pn'), '%.1f s, %.0f GB, %s channels' % (
        n_samples(a) / sample_rate(a), os.path.getsize(p) / 1e9, a['nSavedChans']))
print('free on this drive: %.0f GB' % (shutil.disk_usage(run).free / 1e9))
```

Check that:
- the sync line has about one pulse per second for the whole recording;
- NI and probe durations agree to within a fraction of a second;
- lines that should be active (stim, for example) are, and the pulse count matches the notes;
- the drive for the site has at least 1.2x the probe file size free (2.2x with stim blanking).

### 4.2 Folders

One site folder per SpikeGLX run:

```
E:\Ephys\<area>\<bird>\spikeglx_data\<session>_g0\        raw (never written to)
E:\Analysis\<area>\<bird>\
    project_config.yaml                                    copy another bird's and edit it
    sites\<session>_g0\site_config.yaml                    you write this
    call_analysis\                                         outputs of the notebooks
```

The `npx-*` commands don't read `project_config.yaml`. It is there for the other songephys tools (such as `list-sites`), so copy
`E:\Analysis\RA\Kiwi62-f\project_config.yaml` and change the names and paths.

### 4.3 site_config.yaml

Start from this, or copy a Kiwi62-f site's. Anything left out uses `DEFAULTS` in `songephys/npx/config.py`.

```yaml
bird: <bird>
raw_dir: E:\Ephys\<area>\<bird>\spikeglx_data            # the folder that HOLDS <session>_g0
processed_dir: E:\Analysis\<area>\<bird>\sites\<session>_g0
nwb_dir: E:\Analysis\<area>\<bird>\sites\<session>_g0

session_description: <one line>
timezone: America/New_York

subject:
  subject_id: <bird>
  sex: F
  species: Taeniopygia guttata
  # date_of_birth: YYYY-MM-DD

probe:                     # goes into the NWB as brain coordinates; mark as TODO if unknown, don't invent
  location: <area>
  ml_mm: 0.0               # + right, - left
  ap_mm: 0.0               # + anterior; AP of the posterior-most shank
  depth_mm: 0.0            # tip below the surface
  posterior_shank: 1       # counted from 1

ni:
  analog: {0: mic_female, 1: mic_male, 2: mic_female_dir, 3: speaker_copy}
  digital_lines: {7: sync, 0: stim, 1: pfi1, 2: pfi2, 3: pfi3, 4: pfi4, 5: pfi5, 6: line6}
  syllable_code_lines: []  # [] = no online syllable detector

catgt:
  path: C:\Users\Latho\Documents\Spikeglx_tools\CatGT-win\CatGT.exe
tprime:
  run: false               # optional cross-check of the clock alignment

sessions:
  <session>:               # without _g0
    gate: '0'
    triggers: start,end
    probes: [0]
```

**The `ni` maps, in detail:**
- They are merged with defaults: analog `{0: audio, 1: feedback_copy}`, digital `{0: sync, 1: trigger, 3: feedback,
  4: sound_threshold}`. Name analog 0 and 1 and digital 0, 1, 3 and 4 yourself, or they get those names.
- You can rename a default entry but not remove it. **With only one analog channel saved, the default analog 1 would read the
  digital word as if it were audio.** That case needs a code change first.
- Call the stimulation line `stim`: the events table and stim blanking look for that name.
- The wiring can change between sessions of the same bird, as it did between 261203 and 261207. Check each time.
- If `syllable_code_lines` isn't `[]`, the default is lines 5 and 6.

**Probe geometry** comes from the recording's `.meta` file. No probe map is needed.

**Limits of the code as it stands:**
- Only the first probe in `probes` is sorted and put in the NWB. For a second probe, make a second site config with
  `probes: [1]` and its own `processed_dir` and `nwb_dir`.
- The sync signal must be on an NI *digital* line.
- Only run end to end on this machine with a Neuropixels 2.0 four-shank probe (NP2014). For another type, check the
  geometry and the µV scale.

### 4.4 Electrical stimulation

Skip this if there is none. CatGT's filter spreads each stim artefact over several ms, and Kilosort then finds false spikes in it.
To blank the artefact in a copy of the raw data before filtering, add:

```yaml
stim_blank:
  window_ms: [-0.5, 2.0]   # around each pulse; look at the raw artefact before choosing
  line: stim
```

and under the session, one entry per train in time order (a gap over 5 s starts a new train):

```yaml
    stim_bouts:
    - {bout: 0, polarity: '-', current_ua: 500}
```

Real spikes inside the window are lost, so nothing faster than its end can be seen. Decide on this **before** the first sort;
adding it later means sorting again into a new folder (section 9).

## 5. Sort

```bash
python -m songephys.cli npx-sort <site>/site_config.yaml > <site>/npx_sort.log 2>&1
grep "progress looks" <site>/npx_sort.log
```

If the config lists several sessions, `-s <session>` picks one.

Outputs, in `<site>\catgt_<session>_g0\<session>_g0_imec0\imec0_ks4\` (called the *sort folder* below):

| File | What |
|---|---|
| `spike_times.npy` | samples, probe clock (what phy shows) |
| `spike_times_ni_sec.npy` | **seconds on the NI clock. Use this one with audio, segments or TTLs.** |
| `spike_clusters.npy`, `cluster_group.tsv` | cluster of each spike; labels (Kilosort's until phy saves, then the user's) |
| `events.csv` | NI pulses for phy. `time_s` is the probe clock, `time_ni_s` the NI clock |
| `ni_clock_pieces.csv` | clock alignment check |

**Check the sort:**
- The log ends with `This progress looks :)`.
- In `ni_clock_pieces.csv`, `n_pairs` is about the recording length in seconds. Zero means the clocks were **not** aligned.
- `kilosort4.log` gives good units and drift. For reference, Kiwi62-f had 184–217 good units and 0.6 to 4.5 µm mean drift.
- `drift_amount.png` and `spike_positions.png` look sensible.

**Clocks:** the probe clock and the NI clock drift apart (up to ~11 ms per session here). Never mix `spike_times.npy` with audio times.

## 6. Curate in phy (the user)

```bash
cd <sort folder> && phy template-gui params.py
```

Use the songephys environment. The repo's phy plugins (including spikes aligned to `events.csv`) are already set up in
`~\.phy\phy_config.py`.

After the user saves, `cluster_group.tsv` has a `group` column in place of `KSLabel`. That is how the code tells whether a sort
is curated.

**Don't use `auto-curate` on these sorts as it is.** It assumes the Intan scale of 0.195 µV per count, but these recordings are
about 3 µV per count. Amplitudes would come out ~15x too small and good units would be called mua. It also assumes a
single-shank probe.

## 7. NWB and soundsep segments

### 7.1 Build the NWB

```bash
python -m songephys.cli npx-gen-nwb <site>/site_config.yaml --no-units > <site>/npx_gen_nwb.log 2>&1
```

Without `--no-units` it also adds the units, running the sort first if there isn't one. This writes `<site>\<session>.nwb`.
All times in it are NI-clock seconds from the start of the recording. For triggered recordings, time skips the gaps between files
(`intervals/recording_segments` has the real times).

### 7.2 Segment in soundsep (the user)

```bash
/c/Users/Latho/miniconda3/envs/soundsep/Scripts/sep.exe run
```

Choose **Open NWB file...**. No soundsep project is needed: segments are saved into the NWB, in `intervals/soundsep_segments`.

**Channel numbers are not the NI numbers.** soundsep orders the microphones by name (one called `audio` comes first). With the
config above:

| soundsep channel | microphone |
|---|---|
| 0 | `mic_female` |
| 1 | `mic_female_dir` |
| 2 | `mic_male` |
| 3 | `speaker_copy` |

Ask the user to draw each bird's calls on that bird's own microphone. The analysis uses the channel to decide who called.

**Keep the file safe:**
- Before you open the NWB in any way, even to read it, ask the user whether soundsep has it open or is saving.
- Back up before writing: copy `<session>.nwb` to `<session>.nwb.<reason>.bak`.
- If soundsep shows "No data found", suspect a truncated file. Segments may survive in `_appdata\recovery` next to the
  NWB; the rest can be rebuilt.
- `add-soundsep-segments` is for FeedbackPlease audio, not for these files.

### 7.3 Read the segments

```python
from songephys.analysis import calls as C
segs = C.soundsep_segments(r'<site>\<session>.nwb', name='<session>')
# columns: site, call_id, start, stop, dur, ss_source, ss_channel, ss_tags
print(segs.groupby(['ss_source', 'ss_channel']).size())
segs = C.assign_callers(segs, {'F': dict(bird='<bird>', channel=0, mic='mic_female'),
                               'M': dict(bird='<partner>', channel=2, mic='mic_male')})   # drops other channels
```

Use this rather than reading the table yourself: it corrects the times in old tables that were saved with a rounded sample
rate.

### 7.4 Add the units

With soundsep closed and a backup made:

```bash
python -m songephys.cli npx-add-units <site>/site_config.yaml > <site>/npx_add_units.log 2>&1
```

After more curation or a new sort, add `--clear-old-units`. Without it, a file that already has units is left as it was, with
no error. Replacing units keeps the soundsep segments (tested on a copy). Clusters labelled noise are left out.

### 7.5 Check the NWB

```python
# check_nwb.py <nwb> <sort folder>       (soundsep closed)
import os, sys
import h5py, numpy as np, pandas as pd
from songephys.analysis import calls as C
nwb, ks = sys.argv[1:3]
with h5py.File(nwb, 'r') as f:
    mics = [k for k, g in f['acquisition'].items() if 'starting_time' in g and k != 'ni_digital']
    dur = {k: f['acquisition'][k]['data'].shape[0] / f['acquisition'][k]['starting_time'].attrs['rate'] for k in mics}
    print('channels:', {k: round(v, 1) for k, v in dur.items()})
    ttl = f['acquisition/ttl_events/ttl_name'][:]
    print('TTL pulses:', {k.decode() if isinstance(k, bytes) else k: int(n) for k, n in zip(*np.unique(ttl, return_counts=True))})
    if 'units' in f:
        g = [x.decode() if isinstance(x, bytes) else x for x in f['units/group'][:]]
        st = f['units/spike_times'][:]
        print('units:', pd.Series(g).value_counts().to_dict(), '| spikes from %.2f to %.2f s' % (st.min(), st.max()))
        print('units came from', C.find_ks_dir(nwb))
    else:
        print('no units')
s = C.read_soundsep_table(nwb)
print('segments:', len(s), s.groupby(['source', 'channel']).size().to_dict())
if len(s):
    assert s.stop.max() <= max(dur.values()) + 0.01, 'segments run past the end of the audio'
print(pd.read_csv(os.path.join(ks, 'ni_clock_pieces.csv')).to_string(index=False))
print('curated in phy:', 'group' in pd.read_csv(os.path.join(ks, 'cluster_group.tsv'), sep='\t').columns)
```

Spikes should span the same time range as the audio.

## 8. Rastermap and call analysis

### 8.1 Rastermap

`notebooks/ra_calls/rastermap_session.py` sorts the good units by similar activity. It needs only the sort, not segments, and
doesn't open the NWB. It works for any bird:

```bash
python notebooks/ra_calls/rastermap_session.py "<site>/site_config.yaml"
```

Before curation it stops, because there are no phy labels. `--allow-kslabel` uses Kilosort's labels instead; ask the user first.
With fewer than 200 units it can take several minutes.

It writes:
- `<site>\<session>_rastermap.npz`: soundsep finds this by name and shows the raster under the spectrograms, with the
  segments drawn on top. Reopen the NWB in soundsep to load it.
- `call_analysis\<session>_rastermap\`: the unit order as a CSV, a figure and the settings.

Rerun it after curation. Units below 0.1 Hz are left out.

### 8.2 Notebooks

In `notebooks/ra_calls/`, in this order:

| Notebook | Does | Writes to `call_analysis\<session>_soundsep\` |
|---|---|---|
| `01_call_detection` | loads the soundsep segments, measures each call | `calls.csv` |
| `02_call_clustering` | groups calls into types, separately per bird | `calls_labeled.csv`; also tags **in the NWB** |
| `03_call_responses` | rasters, PSTHs and tests per unit and call type | `unit_call_stats.csv`, `unit_psths\`, `precall_*` |
| `04_rastermap` | rastermap with calls marked, averaged around calls | figures, and the same `.npz` as above |

**The notebooks work for any bird.** Settings are in one file per session, `<session>_calls.yaml`, next to the NWB. Create it with:

```bash
python -m songephys.analysis.call_session "<site>/site_config.yaml"
```

It takes the microphone names from the site config, and never overwrites an existing file. **It can't know which bird is on which
microphone**, so check the file with the user:
- `CALLERS`: one entry per bird, the implanted bird first, each with its soundsep channel (listed at the top of the file) and
  microphone. `null` pools all birds.
- `MIN_CORR: -1` if the user says every segment is a real call, so that every one gets a type.
- `WRITE_TAGS`: off in a new file. When `true`, notebook 02 writes the call types into the NWB; close soundsep first.
- `MERGES`, `DROP`, `RENAME`: the user's choices after seeing the clusters.
- `CALL_TYPES`, `NEXT_SPLIT`, `EXCHANGES`: for 04. Sections without a setting are skipped.

Choose the session with `SESSION` at the top of cell 2 (a folder name in any `E:\Analysis\<area>\<bird>\sites`, or the path of a
`site_config.yaml`), or set `CALL_SESSION` to run without editing the notebook. `--inplace` replaces the plots saved in the
notebook, so for another session write a copy instead:

```bash
CALL_SESSION="<site>/site_config.yaml" python -m jupyter nbconvert --to notebook --execute --output-dir executed_<session> 02_call_clustering.ipynb </dev/null
```

To rerun one in place, for the session it is already set to:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace <notebook>.ipynb </dev/null
```

- The kernel must be `python3`. The one registered as "songephys" hangs VS Code.
- Notebook 03 takes about 15-35 min. Ask the user to close a notebook in VS Code before you change it.
- **Stop after 02's clustering and show the user the clusters.** They choose the merges and names (`MERGES`, `RENAME` in
  `<session>_calls.yaml`), then you rerun 02 and go on. `cluster_review.py <session> <reference>` makes side-by-side sheets
  against an already named session.
- 03 reads the labels from the sort folder, so new phy labels count without rebuilding the NWB. But it finds that
  folder through the NWB's units table, so add the units first or set `KS_DIR`.

### 8.3 Per-unit context plots

The user's preferred layout for two birds calling back and forth is in `call_context_figures.py`. The full description and commands
are in `HANDOFF_Kiwi62f_RA.md`. It works for any session with exactly two
`CALLERS`; `--session` is required.

### 8.4 Your own analysis

```python
import numpy as np
from songephys.analysis import calls as C
units, info = C.load_units(r'<sort folder>', 'good')   # {cluster_id: spike times, NI seconds}
print(len(units), 'good units, curated in phy:', info.attrs['curated'])
onsets = segs.start.values                             # from 7.3
for cid, spikes in list(units.items())[:5]:
    print(cid, C.local_response_test(spikes, onsets, resp=(0, 0.15), base=(-0.6, -0.35)))
```

**What earlier analyses learned:**
- Compare each call with a window before *the same* call, not with silence. Birds call in bouts and firing is higher
  throughout them, so against silence nearly every unit looks responsive.
- Don't use a Wilcoxon signed-rank test on rates from windows of different lengths. It flagged up to 95% of unchanged units.
  `local_response_test` handles this.
- Correct for testing many units (`songephys.analysis.motifs.bh_fdr`).
- For activity before a call, also test isolated calls, so it can't be left over from the previous one.
- Notes in a train share spikes. Count trains, not notes.
- Audio from this rig is sampled at 10.6 kHz, so nothing above 5.3 kHz exists.
- State whether shanks are counted from 0 or 1. Kilosort, the NWB and notebook 03 count from 1.

## 9. Redoing a step

A step runs only if its output file is missing. After changing something:

| Changed | Do this |
|---|---|
| Kilosort settings | set `kilosort.output_name` to a new name, such as `imec{probe}_ks4_v2`, and rerun `npx-sort`. The old sort is kept |
| CatGT settings, or stim blanking | set `processed_dir` to a new subfolder (261211 used `<site>\stim_blanked`), then rerun `npx-sort` |
| `stim_bouts` or line names, for phy | delete the sort folder's `events.csv` (it is generated), then rerun `npx-sort` |
| phy labels, or a new sort | `npx-add-units --clear-old-units`, then the rastermap and notebook 03 |
| `ni` names, subject or probe position | these are written when the NWB is created. Rebuilding means a new file **without the segments**, so ask first |

To rebuild an NWB that has segments, keep the old file and move the segments across with soundsep's transfer option. Compare the
segment counts before and after.

Units are numbered per sort. A unit number means nothing in another sort or session.

## 10. Backups

**The NAS backup covers raw recordings only.** The dataset tracker mirrors `E:\` to `Y:\lathomas` (set in
`~\.songephys\tracker.yaml`):

| Data | On the NAS? | If `E:` is lost |
|---|---|---|
| Raw recording folder (probe, NI, notes, video) | yes, with `datasets backup` | restore it |
| CatGT output, blanked raw copy | no | can be made again from raw |
| Kilosort output | no | can be re-sorted, but **unit numbers and curation won't match** |
| **phy curation** (`cluster_group.tsv`, `spike_clusters.npy` in the sort folder) | **no** | **lost** |
| **NWB, with the soundsep segments and call-type tags** | **no** | **the segments are lost** |
| `site_config.yaml`, call settings, `call_analysis\`, `notebooks\` | no | lost, or slow to redo |

The `.nwb.*.bak` files next to an NWB are on the same drive. They protect against a bad write, not a failed disk.

```bash
python -m songephys.cli datasets scan --no-units           # refresh the status
python -m songephys.cli datasets status -n backup          # raw recordings not fully on the NAS
python -m songephys.cli datasets backup <recording id>     # copies raw to the NAS; never deletes there. Ask the user first
python -m songephys.cli datasets verify <recording id>     # compares file contents; slow
```

- `backup` counts as `ok` when every file is there with the same size. Only `verify` compares contents.
- `part` is often a notes file edited after the copy, or a missing video. Copy it again after the notes are final.
- The `nwb_bk` column shows whether the site's NWB is on the NAS. **No songephys command makes that copy.** Until one exists,
  ask the user how they want it done. At least the NWB, the sort folder without its large `.npy` files, and the
  `.yaml` files are worth copying after each round of segmenting or curating, with soundsep and phy closed.
- Don't delete a raw recording because the tracker says `ok`. Ask, and run `verify` first.

## 11. When something fails

| Symptom | Likely cause |
|---|---|
| Exit code 0 but no output | a step failed: search the log for `Traceback` and `:(` |
| `No raw ap.bin files for ...` | `raw_dir` should hold `<session>_g0`; the session name shouldn't include `_g0` |
| `WinError 2` in `RunCatGT` | wrong `catgt.path` |
| `CatGT did not produce ...` | read `CatGT.log` in `processed_dir` |
| `FileNotFoundError` ending in `xd_..._500.txt` | no sync edges extracted: check the sync line in 4.1 |
| `spike_times_ni_sec.npy and spike_clusters.npy differ in length` | the sort changed after alignment: rerun the alignment |
| An NWB is locked or can't be opened | soundsep or a notebook has it open: ask, don't stop their program |
| Units didn't change after curating | `--clear-old-units` was left out |
| Two microphones are swapped | channel order (7.2), or the wiring changed |

If `npx-gen-nwb` fails partway, the NWB may exist but be incomplete. Run it again; it adds what is missing.

## 12. Before you say it's done

- [ ] Every log ends with `This progress looks :)`.
- [ ] `check_nwb.py` shows the right microphones, units, segments and TTL counts.
- [ ] Clock pairs match the recording length.
- [ ] You looked at one spectrogram per microphone, and at a few rasters around calls.
- [ ] The user knows what is still missing: phy curation, brain coordinates, date of birth, anything marked TODO.
- [ ] Results say which labels they use (phy or Kilosort) and how many calls and units.
- [ ] The raw recording is on the NAS, and the user knows the site folder isn't (section 10).
- [ ] You told the user where each output is. Nothing was committed.

If the user uses the dataset tracker (see `README.md`), `python -m songephys.cli datasets scan --no-units` updates it. Without
`--no-units` it opens every NWB, so only do that with soundsep closed.
